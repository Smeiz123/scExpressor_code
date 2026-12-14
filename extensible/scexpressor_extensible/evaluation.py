"""Evaluate the target panel and save spot-aligned predictions."""

import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

from .data import ordered_token_names, prepare_spatial_expanded_batch, select_seed_outputs
from .runtime import get_model, is_main_process
from .spatial_gcn import compute_spatial_smoothness_metrics


def _tensor_to_numpy_2d(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    return arr


def build_adt_prediction_adata(
    predicted_adt_data,
    true_adt_data,
    obs_names,
    adt_token_dict,
    template_adata=None,
):
    """
    Pack pred/true ADT tensors into one AnnData for filtered cells.

    - X / layers['prediction']: model prediction
    - layers['ground_truth']: preprocessed true ADT
    - obs_names: post RNA∩ADT intersection barcodes (same order as test_loader)
    - var_names: protein names in token-dict order
    """
    protein_names = ordered_token_names(adt_token_dict)
    col_indices = [int(adt_token_dict[name]) for name in protein_names]

    pred = _tensor_to_numpy_2d(predicted_adt_data)[:, col_indices].astype(np.float32)
    true = _tensor_to_numpy_2d(true_adt_data)[:, col_indices].astype(np.float32)

    obs_names = pd.Index([str(x) for x in list(obs_names)])
    if len(obs_names) != pred.shape[0]:
        raise ValueError(
            f"obs_names length ({len(obs_names)}) != prediction rows ({pred.shape[0]}). "
            "AnnData export requires shuffle=False and matching post-preprocess cell order."
        )
    if pred.shape != true.shape:
        raise ValueError(f"pred/true shape mismatch: {pred.shape} vs {true.shape}")

    if template_adata is not None and list(template_adata.obs_names.astype(str)) == list(obs_names):
        obs = template_adata.obs.copy()
        obsm = {key: value.copy() for key, value in template_adata.obsm.items()}
        uns = dict(template_adata.uns)
    else:
        obs = pd.DataFrame(index=obs_names)
        obsm = {}
        uns = {}

    adata = ad.AnnData(
        X=pred,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(protein_names, name="protein_name")),
        obsm=obsm,
        uns=uns,
    )
    adata.layers["prediction"] = pred.copy()
    adata.layers["ground_truth"] = true
    return adata


def save_adt_prediction_adata(
    predicted_adt_data,
    true_adt_data,
    obs_names,
    adt_token_dict,
    output_path,
    logger=None,
    template_adata=None,
):
    adata = build_adt_prediction_adata(
        predicted_adt_data,
        true_adt_data,
        obs_names,
        adt_token_dict,
        template_adata=template_adata,
    )
    adata.write_h5ad(output_path)
    if logger is not None:
        logger.info(
            f"Saved ADT prediction AnnData to {output_path} "
            f"(n_obs={adata.n_obs}, n_vars={adata.n_vars})"
        )
    return adata

def gather_tensor_by_cell_idx(local_tensor, local_cell_idx, n_cells):
    """Gather per-rank eval shards and restore original cell order."""
    local_tensor = local_tensor.detach().cpu()
    local_cell_idx = local_cell_idx.detach().cpu().long().view(-1)
    if local_tensor.shape[0] != local_cell_idx.shape[0]:
        raise ValueError(
            f"Tensor rows ({local_tensor.shape[0]}) != cell_idx length ({local_cell_idx.shape[0]})"
        )

    if not dist.is_initialized() or dist.get_world_size() == 1:
        out = torch.zeros((n_cells,) + tuple(local_tensor.shape[1:]), dtype=local_tensor.dtype)
        out[local_cell_idx] = local_tensor
        return out

    world_size = dist.get_world_size()
    gathered_t = [None] * world_size
    gathered_i = [None] * world_size
    dist.all_gather_object(gathered_t, local_tensor)
    dist.all_gather_object(gathered_i, local_cell_idx)

    all_t = torch.cat(gathered_t, dim=0)
    all_i = torch.cat(gathered_i, dim=0)
    out = torch.zeros((n_cells,) + tuple(all_t.shape[1:]), dtype=all_t.dtype)
    out[all_i] = all_t
    return out

def performance(
    model,
    loader,
    device,
    vocab,
    pad_token,
    protein_names,
    adt_token_dict,
    save_dir,
    logger,
    rank=0,
    epoch=0,
    save_outputs=True,
    cell_obs_names=None,
    template_adata=None,
    metric_label="Evaluation",
    write_metrics_file=True,
    use_spatial_gcn=True,
    spatial_k=6,
    full_data_pt=None,
    knn_idx=None,
    spatial_gcn_layers=1,
    spatial_hops=1,
    collect_embeddings=False,
):
    model.eval()
    predicted_adt_data = []
    true_adt_data = []
    cross_embeddings = []
    cell_indices = []
    n_cells = len(loader.dataset)
    with torch.no_grad():
        for batch, batch_data in enumerate(loader):
            batch_data, spatial_adj, seed_pos = prepare_spatial_expanded_batch(
                batch_data,
                full_data_pt,
                knn_idx,
                device,
                use_spatial_gcn=use_spatial_gcn,
                num_hops=spatial_hops,
            )

            input_gene_ids = batch_data["gene_ids"].to(device)
            input_gene_values = batch_data["gene_values"].to(device)
            target_gene_values = batch_data["target_gene_values"].to(device)
            src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
            
            species_values = batch_data["species_values"].to(device)
            input_protein_ids = batch_data["protein_ids"].to(device)
            input_protein_values = batch_data["protein_values"].to(device)
            target_protein_values = batch_data["target_protein_values"].to(device)
            protein_valid_mask = batch_data["protein_valid_mask"].to(device)

            batch_cell_idx = batch_data["cell_idx"].detach().cpu().long().view(-1)
            if seed_pos is not None:
                batch_cell_idx = batch_cell_idx[seed_pos.detach().cpu().long().view(-1)]

            # 获取实际的模型对象（处理DDP包装）
            actual_model = get_model(model)
            with torch.cuda.amp.autocast():
                output_dict, transformer_out = actual_model.rna_model(
                    input_gene_ids, input_gene_values, species_values, src_key_padding_mask=src_key_padding_mask,
                    batch_labels=None,
                    CLS=False,
                    CCE=False,
                    MVC=False,
                    ECS=False
                )
                adt_embeddings, adt_to_out, adt_to_out_quantiles, adt_gene_atten, labels_adt_data, adt_mask = actual_model.adt_model(
                input_protein_id=input_protein_ids,
                input_protein_values=input_protein_values,
                target_protein_values=target_protein_values,
                rna_embedding=transformer_out,
                protein_mask=protein_valid_mask,
                rna_mask=src_key_padding_mask,
                output_atten=False,
                spatial_adj=spatial_adj,
)
            adt_to_out, labels_adt_data, adt_embeddings = select_seed_outputs(
                seed_pos, adt_to_out, labels_adt_data, adt_embeddings
            )
            predicted_adt_data.append(adt_to_out.cpu().squeeze(-1))
            true_adt_data.append(labels_adt_data.cpu())
            if collect_embeddings:
                cross_embeddings.append(adt_embeddings.cpu())
            cell_indices.append(batch_cell_idx)
        predicted_adt_data = torch.cat(predicted_adt_data, dim=0)
        true_adt_data = torch.cat(true_adt_data, dim=0)
        cross_embeddings = torch.cat(cross_embeddings, dim=0) if collect_embeddings else None
        cell_indices = torch.cat(cell_indices, dim=0)

        predicted_adt_data = gather_tensor_by_cell_idx(predicted_adt_data, cell_indices, n_cells)
        true_adt_data = gather_tensor_by_cell_idx(true_adt_data, cell_indices, n_cells)
        if collect_embeddings:
            cross_embeddings = gather_tensor_by_cell_idx(cross_embeddings, cell_indices, n_cells)
        if dist.is_initialized():
            dist.barrier()

        # Evaluate only on requested target proteins (e.g. newly expanded ones).
        target_names = [name for name in list(protein_names) if name in adt_token_dict]
        target_indices = [int(adt_token_dict[name]) for name in target_names]
        if not target_indices:
            raise ValueError("No valid evaluation target proteins found in adt_token_dict")

        predicted_eval_data = predicted_adt_data[:, target_indices].numpy()
        true_eval_data = true_adt_data[:, target_indices].numpy()
        if is_main_process(rank):
            logger.info(f"Epoch {epoch}, predicted_adt_data shape: {predicted_adt_data.shape}")
            logger.info(f"Epoch {epoch}, true_adt_data shape: {true_adt_data.shape}")
            logger.info(f"Epoch {epoch}, eval target proteins: {len(target_indices)}")
            if collect_embeddings:
                logger.info(f"Epoch {epoch}, adt_embeddings shape: {cross_embeddings.shape}")
        mse = mean_squared_error(true_eval_data, predicted_eval_data, multioutput='uniform_average')
        global_avg_rmse = np.sqrt(mse)
        rmse_scores = {}
        pearson_scores = {}
        for local_i, protein in enumerate(target_names):
            true_protein = true_eval_data[:, local_i]
            pred_protein = predicted_eval_data[:, local_i]
            mse_protein = mean_squared_error(true_protein, pred_protein)
            rmse_scores[protein] = np.sqrt(mse_protein)
            if len(np.unique(true_protein)) < 2 or len(np.unique(pred_protein)) < 2:
                if is_main_process(rank):
                    logger.warning(f"Protein {protein}: Insufficient unique values for Pearson correlation")
                pearson_scores[protein] = np.nan
            else:
                pearson_corr, _ = pearsonr(true_protein, pred_protein)
                pearson_scores[protein] = pearson_corr
        
        valid_pearsons = [score for score in pearson_scores.values() if not np.isnan(score)]
        mean_pearson = np.mean(valid_pearsons) if valid_pearsons else np.nan

        spatial_metrics = compute_spatial_smoothness_metrics(
            predicted_eval_data,
            true_eval_data,
            knn_idx,
            protein_indices=list(range(len(target_indices))),
        )
        
        if is_main_process(rank):
            log_msg = (
                f"{metric_label} Epoch {epoch}, "
                f"Global Avg RMSE: {global_avg_rmse:.4f}, "
                f"Mean Pearson: {mean_pearson:.4f}, "
                f"SSE_ratio: {spatial_metrics['mean_sse_ratio']:.4f}, "
                f"|ΔMoran|: {spatial_metrics['mean_abs_moran_diff']:.4f}, "
                f"std_ratio: {spatial_metrics['mean_std_ratio']:.4f}, "
                f"Moran_pred: {spatial_metrics['mean_moran_pred']:.4f}, "
                f"Moran_true: {spatial_metrics['mean_moran_true']:.4f}"
            )
            logger.info(log_msg)
            if write_metrics_file:
                with open(os.path.join(save_dir, "metrics.txt"), "a") as f:
                    f.write(log_msg + "\n")
                    f.write("Per-protein Pearson correlations:\n")
                    for protein, score in pearson_scores.items():
                        f.write(f"  {protein}: {score:.4f}\n")
                    f.write("Spatial smoothness (monitor only):\n")
                    for k, v in spatial_metrics.items():
                        f.write(f"  {k}: {v}\n")
            
        return predicted_adt_data, true_adt_data, rmse_scores, pearson_scores, mean_pearson, global_avg_rmse, cross_embeddings, spatial_metrics
