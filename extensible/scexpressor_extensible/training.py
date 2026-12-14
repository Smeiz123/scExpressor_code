"""Fine-tune the pretrained model, then train the spatial refinement module."""

import json
import os

import numpy as np
import torch
import torch.distributed as dist
from scgpt.loss import masked_mse_loss

from .adt_decoder import quantile_loss
from .data import prepare_spatial_expanded_batch, select_seed_outputs
from .evaluation import performance
from .runtime import get_model, is_main_process


def zero_loss_like(reference):
    return reference.sum() * 0.0

def param_group_name(param_name: str) -> str:
    """Classify CombinedModel parameter into spatial_gcn / decoder / backbone."""
    name = param_name
    if name.startswith("module."):
        name = name[len("module.") :]
    if "spatial_gcn" in name:
        return "spatial_gcn"
    if ".to_out1." in name or ".to_out2." in name or name.endswith("to_out1") or name.endswith("to_out2"):
        return "decoder"
    return "backbone"


def stage_spatial_gcn_enabled(use_spatial_gcn, stage):
    """Whether this stage runs Spatial GCN + neighbor expansion.

    Stage 1 bypasses GCN (original scExpressor). Stage 2/3 and unstaged
    (``stage is None``) keep the CLI flag.
    """
    if not use_spatial_gcn:
        return False
    return stage != 1


def apply_finetune_stage(model, stage: int, logger=None, rank=0):
    """Freeze/unfreeze parameters for the three-stage schedule.

    1: original scExpressor (backbone + decoder), freeze Spatial GCN
    2: Spatial GCN only
    3: all parameters
    """
    actual = get_model(model)
    n_on = {"spatial_gcn": 0, "decoder": 0, "backbone": 0}
    n_off = {"spatial_gcn": 0, "decoder": 0, "backbone": 0}
    for name, param in actual.named_parameters():
        group = param_group_name(name)
        if stage == 1:
            trainable = group != "spatial_gcn"
        elif stage == 2:
            trainable = group == "spatial_gcn"
        else:
            trainable = True
        param.requires_grad = trainable
        if trainable:
            n_on[group] += param.numel()
        else:
            n_off[group] += param.numel()
    if logger is not None and is_main_process(rank):
        logger.info(
            f"Finetune stage={stage}: "
            f"trainable params spatial_gcn={n_on['spatial_gcn']}, "
            f"decoder={n_on['decoder']}, backbone={n_on['backbone']}; "
            f"frozen spatial_gcn={n_off['spatial_gcn']}, "
            f"frozen decoder={n_off['decoder']}, frozen backbone={n_off['backbone']}; "
            f"GCN forward={'bypass (no neighbor expand)' if stage == 1 else 'enabled'}"
        )
    return stage


def build_stage_optimizer(model, stage, lr_backbone, lr_new, eps=1e-4):
    """Build Adam with differential LRs for Spatial GCN vs original scExpressor."""
    actual = get_model(model)
    groups = {"spatial_gcn": [], "decoder": [], "backbone": []}
    for name, param in actual.named_parameters():
        if not param.requires_grad:
            continue
        groups[param_group_name(name)].append(param)

    param_groups = []
    if groups["spatial_gcn"]:
        param_groups.append({"params": groups["spatial_gcn"], "lr": lr_new, "name": "spatial_gcn"})
    if groups["decoder"]:
        param_groups.append({"params": groups["decoder"], "lr": lr_backbone, "name": "decoder"})
    if groups["backbone"]:
        param_groups.append({"params": groups["backbone"], "lr": lr_backbone, "name": "backbone"})
    if not param_groups:
        raise RuntimeError(f"No trainable parameters for finetune stage {stage}")
    return torch.optim.Adam(param_groups, eps=eps)


def rebuild_stage_runtime(model, stage, lr_backbone, lr_spatial, amp_eps, logger, rank):
    """Apply freeze mask and rebuild optimizer/scheduler/warmup for a stage."""
    apply_finetune_stage(model, stage, logger=logger, rank=rank)
    optimizer = build_stage_optimizer(
        model, stage, lr_backbone=lr_backbone, lr_new=lr_spatial, eps=amp_eps
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.MultiplicativeLR(
        optimizer, lr_lambda=lambda e: 0.9 if e > 0 and e % 5 == 0 else 1.0
    )
    return optimizer, base_lrs, scheduler


def restore_checkpoint_if_exists(model, path, device, logger=None, rank=0, label=""):
    if not os.path.exists(path):
        if logger is not None and is_main_process(rank):
            logger.warning(
                f"No checkpoint at {path}{(' (' + label + ')') if label else ''}; "
                "continuing from current weights."
            )
        return False
    state = torch.load(path, map_location=device)
    get_model(model).load_state_dict(state)
    if logger is not None and is_main_process(rank):
        logger.info(f"Restored {label or 'checkpoint'} from {path}")
    return True


def set_warmup_lrs(optimizer, base_lrs, global_step, warmup_steps):
    """Linear warmup over the first ``warmup_steps`` optimizer steps. Returns scale."""
    if warmup_steps <= 0:
        scale = 1.0
    else:
        scale = min(1.0, float(global_step + 1) / float(warmup_steps))
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr * scale
    return scale

# 训练函数
def train(
    model,
    loader,
    device,
    vocab,
    pad_token,
    optimizer,
    scaler,
    config,
    logger,
    rank=0,
    use_spatial_gcn=True,
    spatial_k=6,
    full_data_pt=None,
    knn_idx=None,
    spatial_gcn_layers=1,
    spatial_hops=1,
    warmup_steps=0,
    base_lrs=None,
    global_step=0,
):
    model.train()
    loss_sum = 0.0
    num_batches = len(loader)
    criterion = masked_mse_loss
    criterion_quantile = quantile_loss

    for batch, batch_data in enumerate(loader, start=1):
        if base_lrs is not None:
            set_warmup_lrs(optimizer, base_lrs, global_step, warmup_steps)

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

        # 获取实际的模型对象（处理DDP包装）
        actual_model = get_model(model)
        with torch.cuda.amp.autocast():
            embedding_output = actual_model.rna_model.encoder.embedding(input_gene_ids)
        if torch.isnan(embedding_output).any() or torch.isinf(embedding_output).any():
            print(f"Batch {batch}: NaN or Inf in embedding_output")
        with torch.cuda.amp.autocast():
            output_dict, transformer_out = actual_model.rna_model(
            input_gene_ids, input_gene_values, species_values, src_key_padding_mask=src_key_padding_mask,
            batch_labels=None, CLS=config["CLS"], CCE=config["CCE"], MVC=config["MVC"], ECS=config["ECS"]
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

        (
            mlm_output,
            target_gene_values,
            input_gene_values,
            adt_to_out,
            labels_adt_data,
            input_protein_values,
            protein_valid_mask,
        ) = select_seed_outputs(
            seed_pos,
            output_dict["mlm_output"],
            target_gene_values,
            input_gene_values,
            adt_to_out,
            labels_adt_data,
            input_protein_values,
            protein_valid_mask,
        )
        output_dict = dict(output_dict)
        output_dict["mlm_output"] = mlm_output

        if torch.isnan(output_dict["mlm_output"]).any():
            logger.warning(f"Batch {batch}: NaN in mlm_output")
        if torch.isnan(adt_to_out).any():
            logger.warning(f"Batch {batch}: NaN in adt_to_out")
        if torch.isnan(transformer_out).any():
            logger.warning(f"Batch {batch}: NaN in transformer_out")

        masked_gene_positions = input_gene_values.eq(-1)
        masked_protein_positions = input_protein_values.eq(-1) & protein_valid_mask
        
        if masked_gene_positions.any():
            loss_mlm = 0.01 * criterion(output_dict["mlm_output"], target_gene_values, masked_gene_positions)
        else:
            loss_mlm = zero_loss_like(output_dict["mlm_output"])
        if masked_protein_positions.any():
            loss_adt_mse = 10 * criterion(adt_to_out.squeeze(-1), labels_adt_data, masked_protein_positions)
            loss_adt_quantile = 1 * criterion_quantile(adt_to_out, labels_adt_data, masked_protein_positions )
        else:
            loss_adt_mse = zero_loss_like(adt_to_out)
            loss_adt_quantile = zero_loss_like(adt_to_out)
        #TODO check if it is useful to include quantile loss
        loss = loss_mlm + loss_adt_mse + loss_adt_quantile

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            logger.warning(f"Batch {batch}: NaN or Inf in total loss")

        optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        global_step += 1

        loss_sum += loss.item()
        if is_main_process(rank) and (batch % 10 == 0 or batch == num_batches):
            logger.info("Training batch %d/%d, mean loss %.6f", batch, num_batches, loss_sum / batch)

    return global_step

def fit_spatial(
    args, model, train_entries, validation_entries, test_loader, test_pt, test_knn_idx,
    test_adata, test_protein_names, adt_token_dict, vocab, config, device, distributed, logger, rank,
):
    """Train using reference validation and return the held-out query predictions."""
    if is_main_process(rank):
        logger.info(
            f"Starting fine-tuning across {len(train_entries)} independent datasets..."
        )
    stage_best_pearson = -np.inf
    best_model_pearson = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    stage_epoch_count = 0
    use_staged = True
    current_stage = 1
    global_step = 0
    amp_eps = 1e-4
    optimizer, base_lrs, scheduler = rebuild_stage_runtime(
        model, current_stage, args.lr, args.lr_spatial, amp_eps, logger, rank,
    )
    scaler = torch.cuda.amp.GradScaler()
    early_stop_patience = args.early_stop_patience
    best_model_path = os.path.join(args.save_dir, "best_model.pt")
    stage_best_path = os.path.join(args.save_dir, f"best_stage{current_stage or 1}.pt")

    def stage_max_epochs(stage):
        if stage == 1:
            return args.stage1_max_epochs
        if stage == 2:
            return args.stage2_max_epochs
        return 0

    def stage_no_early_stop_epochs(stage):
        if stage == 1:
            return args.stage1_no_early_stop_epochs
        if stage == 2:
            return args.stage2_no_early_stop_epochs
        return 0

    def save_finetune_checkpoint(epoch, mean_pearson, dataset_metrics, selection):
        nonlocal best_epoch, best_model_pearson
        model_state = get_model(model).state_dict()
        torch.save(model_state, best_model_path)
        if use_staged:
            torch.save(model_state, stage_best_path)
        best_epoch = epoch
        if mean_pearson is not None and not np.isnan(mean_pearson):
            best_model_pearson = float(mean_pearson)
        with open(
            os.path.join(args.save_dir, "best_validation_metrics.json"),
            "w",
        ) as f:
            json.dump(
                {
                    "epoch": epoch,
                    "stage": current_stage,
                    "selection": selection,
                    "validation_mean_pearson": (
                        None
                        if mean_pearson is None or np.isnan(mean_pearson)
                        else float(mean_pearson)
                    ),
                    "datasets": dataset_metrics,
                },
                f,
                indent=4,
            )
        logger.info(
            f"Saved {selection} model for epoch {epoch} "
            f"(stage={current_stage or 'all'})."
        )

    for epoch in range(1, args.epochs + 1):
        if is_main_process(rank):
            logger.info(f"Epoch {epoch}/{args.epochs} (stage {current_stage or 'all'})")

        # 为每个分布式 sampler 设置不同且可复现的 epoch。
        for dataset_idx, entry in enumerate(train_entries):
            if distributed and hasattr(entry["loader"].sampler, "set_epoch"):
                entry["loader"].sampler.set_epoch(
                    epoch * len(train_entries) + dataset_idx
                )

        # 不拼接数据；每个 epoch 随机数据集顺序，依次更新同一模型。
        dataset_order = np.random.RandomState(args.seed + epoch).permutation(
            len(train_entries)
        )
        if is_main_process(rank):
            logger.info(
                "Training dataset order: "
                + " -> ".join(
                    train_entries[int(i)]["name"] for i in dataset_order
                )
            )
        for order_idx in dataset_order:
            entry = train_entries[int(order_idx)]
            if is_main_process(rank):
                logger.info(
                    f"Training dataset '{entry['name']}' "
                    f"({len(entry['loader'])} batches)"
                )
            global_step = train(
                model,
                entry["loader"],
                device,
                vocab,
                "<pad>",
                optimizer,
                scaler,
                config,
                logger,
                rank,
                use_spatial_gcn=stage_spatial_gcn_enabled(args.use_spatial_gcn, current_stage),
                spatial_k=args.spatial_k,
                full_data_pt=entry["pt"],
                knn_idx=entry["knn_idx"],
                spatial_gcn_layers=args.spatial_gcn_layers,
                spatial_hops=args.spatial_hops,
                warmup_steps=args.warmup_steps,
                base_lrs=base_lrs,
                global_step=global_step,
            )

        if is_main_process(rank):
            logger.info(
                "Evaluating held-out training validation split for early stopping..."
            )
        validation_mean_pearsons = []
        validation_dataset_metrics = {}
        for validation_entry in validation_entries:
            (
                _,
                _,
                _,
                validation_pearson_scores,
                validation_mean_pearson,
                validation_global_avg_rmse,
                _,
                _,
            ) = performance(
                model,
                validation_entry["loader"],
                device,
                vocab,
                "<pad>",
                validation_entry["protein_names"],
                adt_token_dict,
                args.save_dir,
                logger,
                rank,
                epoch,
                save_outputs=False,
                cell_obs_names=validation_entry["obs_names"],
                template_adata=validation_entry["template_adata"],
                metric_label=(
                    f"Validation[{validation_entry['name']}]"
                ),
                write_metrics_file=False,
                use_spatial_gcn=stage_spatial_gcn_enabled(args.use_spatial_gcn, current_stage),
                spatial_k=args.spatial_k,
                full_data_pt=validation_entry["pt"],
                knn_idx=validation_entry["knn_idx"],
                spatial_gcn_layers=args.spatial_gcn_layers,
                spatial_hops=args.spatial_hops,
            )
            validation_dataset_metrics[validation_entry["name"]] = {
                "mean_pearson": float(validation_mean_pearson),
                "global_avg_rmse": float(validation_global_avg_rmse),
                "pearson_scores": {
                    name: float(score)
                    for name, score in validation_pearson_scores.items()
                },
            }
            if not np.isnan(validation_mean_pearson):
                validation_mean_pearsons.append(
                    float(validation_mean_pearson)
                )

        mean_pearson = (
            float(np.mean(validation_mean_pearsons))
            if validation_mean_pearsons
            else np.nan
        )
        if is_main_process(rank):
            logger.info(
                f"Epoch {epoch}, aggregate validation Mean Pearson: "
                f"{mean_pearson:.4f}"
            )

        # Report test metrics for monitoring only. These values are never
        # used for checkpoint selection or the early-stopping decision.
        if is_main_process(rank):
            logger.info(
                "Evaluating test data for reporting only "
                "(not used for early stopping)..."
            )
        performance(
            model,
            test_loader,
            device,
            vocab,
            "<pad>",
            test_protein_names,
            adt_token_dict,
            args.save_dir,
            logger,
            rank,
            epoch,
            save_outputs=False,
            cell_obs_names=test_adata.obs_names,
            template_adata=test_adata,
            metric_label="Test",
            write_metrics_file=True,
            use_spatial_gcn=stage_spatial_gcn_enabled(args.use_spatial_gcn, current_stage),
            spatial_k=args.spatial_k,
            full_data_pt=test_pt,
            knn_idx=test_knn_idx,
            spatial_gcn_layers=args.spatial_gcn_layers,
            spatial_hops=args.spatial_hops,
        )

        stage_epoch_count += 1
        stop_training = False
        advance_stage = False
        stage2_keep_latest = bool(use_staged and current_stage == 2)
        in_no_early_stop_window = (
            use_staged
            and current_stage in (1, 2)
            and stage_epoch_count <= stage_no_early_stop_epochs(current_stage)
        )
        if is_main_process(rank):
            if stage2_keep_latest:
                if np.isnan(mean_pearson):
                    logger.warning(
                        f"Stage 2 epoch {epoch}: validation Mean Pearson is NaN; "
                        "skipping latest-checkpoint overwrite."
                    )
                    if not in_no_early_stop_window:
                        epochs_without_improvement += 1
                else:
                    if mean_pearson > stage_best_pearson:
                        stage_best_pearson = mean_pearson
                        epochs_without_improvement = 0
                    elif not in_no_early_stop_window:
                        epochs_without_improvement += 1
                    save_finetune_checkpoint(
                        epoch,
                        mean_pearson,
                        validation_dataset_metrics,
                        "latest",
                    )
                    logger.info(
                        f"Stage 2 epoch {epoch}: kept latest weights "
                        f"(val Mean Pearson={mean_pearson:.4f}"
                        + (
                            "; early-stop disabled"
                            if in_no_early_stop_window
                            else (
                                f"; no improvement "
                                f"{epochs_without_improvement}/{early_stop_patience}"
                            )
                        )
                        + ")."
                    )
            elif np.isnan(mean_pearson):
                if not in_no_early_stop_window:
                    epochs_without_improvement += 1
                logger.info(
                    f"Validation Mean Pearson is NaN. "
                    + (
                        "Early-stop disabled "
                        if in_no_early_stop_window
                        else (
                            "No improvement for "
                            f"{epochs_without_improvement}/{early_stop_patience} epochs "
                        )
                    )
                    + f"in stage {current_stage or 'all'}."
                )
            elif mean_pearson > stage_best_pearson:
                stage_best_pearson = mean_pearson
                epochs_without_improvement = 0
                logger.info(
                    "Validation Mean Pearson improved to "
                    f"{stage_best_pearson:.4f} "
                    f"(stage={current_stage or 'all'}, epoch {epoch})."
                )
                save_finetune_checkpoint(
                    epoch,
                    mean_pearson,
                    validation_dataset_metrics,
                    "validation-best",
                )
            else:
                if not in_no_early_stop_window:
                    epochs_without_improvement += 1
                logger.info(
                    "Validation Mean Pearson did not improve. Stage best: "
                    f"{stage_best_pearson:.4f}, "
                    f"current: {mean_pearson:.4f}. "
                    + (
                        "Early-stop disabled "
                        if in_no_early_stop_window
                        else (
                            "No improvement for "
                            f"{epochs_without_improvement}/{early_stop_patience} epochs "
                        )
                    )
                    + f"in stage {current_stage or 'all'}."
                )

            hit_patience = (
                (not in_no_early_stop_window)
                and epochs_without_improvement >= early_stop_patience
            )
            hit_stage_cap = (
                use_staged
                and current_stage in (1, 2)
                and stage_max_epochs(current_stage) > 0
                and stage_epoch_count >= stage_max_epochs(current_stage)
            )
            if not use_staged:
                if hit_patience:
                    logger.info(
                        f"Early stopping at epoch {epoch}: validation Mean Pearson "
                        f"did not improve for {early_stop_patience} consecutive epochs. "
                        f"Best epoch: {best_epoch}."
                    )
                stop_training = hit_patience
            elif current_stage == 3:
                if hit_patience:
                    logger.info(
                        f"Stage 3 early stop at epoch {epoch}: validation Mean Pearson "
                        f"did not improve for {early_stop_patience} consecutive epochs. "
                        f"Best epoch: {best_epoch}."
                    )
                stop_training = hit_patience
            elif hit_patience or hit_stage_cap:
                if current_stage == 2:
                    reason = "patience" if hit_patience else "stage max epochs"
                    logger.info(
                        f"Stage 2 finished at epoch {epoch} ({reason}). "
                        "Keeping latest stage-2 weights before entering the next stage."
                    )
                else:
                    reason = "patience" if hit_patience else "stage max epochs"
                    logger.info(
                        f"Stage {current_stage} finished at epoch {epoch} ({reason}). "
                        "Restoring stage-best weights before entering the next stage."
                    )
                advance_stage = True

        if distributed:
            flags = torch.tensor(
                [int(stop_training), int(advance_stage)],
                device=device,
                dtype=torch.int32,
            )
            dist.broadcast(flags, src=0)
            stop_training = bool(flags[0].item())
            advance_stage = bool(flags[1].item())

        if use_staged and (stop_training or advance_stage):
            if distributed:
                dist.barrier()
            restore_label = (
                "stage 2 latest"
                if current_stage == 2
                else f"stage {current_stage} best"
            )
            restored = restore_checkpoint_if_exists(
                model,
                stage_best_path,
                device,
                logger,
                rank,
                label=restore_label,
            )
            if not restored and is_main_process(rank):
                logger.warning(
                    f"Stage {current_stage} produced no checkpoint "
                    f"(path={stage_best_path}); keeping current weights."
                )

        if stop_training:
            break

        if use_staged and advance_stage:
            current_stage += 1
            optimizer, base_lrs, scheduler = rebuild_stage_runtime(
                model, current_stage, args.lr, args.lr_spatial, amp_eps, logger, rank
            )
            global_step = 0
            stage_best_pearson = -np.inf
            epochs_without_improvement = 0
            stage_epoch_count = 0
            stage_best_path = os.path.join(
                args.save_dir, f"best_stage{current_stage}.pt"
            )
            if is_main_process(rank):
                logger.info(
                    f"Entered stage {current_stage} after global epoch {epoch}."
                )

        scheduler.step()

    # Restore the checkpoint selected only by the training-derived
    # validation split, then evaluate the held-out test set exactly once.
    if distributed:
        dist.barrier()
    if not best_epoch or not os.path.exists(best_model_path):
        raise RuntimeError(
            "No best validation checkpoint was saved; validation metrics "
            "were NaN for every epoch."
        )
    best_model_state = torch.load(best_model_path, map_location=device)
    get_model(model).load_state_dict(best_model_state)
    if distributed:
        dist.barrier()

    if is_main_process(rank):
        logger.info(
            f"Loaded validation-selected epoch {best_epoch}; "
            "evaluating held-out test data once."
        )
    (
        predicted_adt_data,
        true_adt_data,
        rmse_scores,
        pearson_scores,
        test_mean_pearson,
        global_avg_rmse,
        cross_embeddings,
        spatial_metrics,
    ) = performance(
        model,
        test_loader,
        device,
        vocab,
        "<pad>",
        test_protein_names,
        adt_token_dict,
        args.save_dir,
        logger,
        rank,
        best_epoch,
        save_outputs=False,
        cell_obs_names=test_adata.obs_names,
        template_adata=test_adata,
        metric_label="Held-out test",
        use_spatial_gcn=stage_spatial_gcn_enabled(args.use_spatial_gcn, current_stage),
        spatial_k=args.spatial_k,
        full_data_pt=test_pt,
        knn_idx=test_knn_idx,
        spatial_gcn_layers=args.spatial_gcn_layers,
        spatial_hops=args.spatial_hops,
        collect_embeddings=args.save_embeddings,
    )

    return (
        predicted_adt_data, true_adt_data, rmse_scores, pearson_scores, test_mean_pearson,
        global_avg_rmse, cross_embeddings, spatial_metrics,
    ), {
        "selected_epoch": best_epoch,
        "validation_mean_pearson": float(best_model_pearson),
        "final_stage": current_stage,
    }
