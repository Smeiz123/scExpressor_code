"""Prepare paired RNA and ADT for the extensible scExpressor workflows."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
import scipy.sparse as sp
import torch
from scgpt.preprocess import Preprocessor
from scgpt.tokenizer import random_mask_value
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .runtime import is_main_process
from .spatial_gcn import (
    build_global_knn_index, build_subgraph_adj_from_knn, expand_indices_with_neighbors,
    extract_spatial_coords, seed_positions_in_expanded,
)

MAX_PROTEIN_SLOTS = 500
TONSIL_ADDONS_PROTEIN_MAP = {}


def ordered_token_names(adt_token_dict):
    items = sorted(adt_token_dict.items(), key=lambda kv: kv[1])
    values = [idx for _, idx in items]
    if values != list(range(len(values))):
        raise ValueError(
            "adt_token_dict values must be contiguous 0..N-1; "
            f"got size={len(values)}, max={max(values) if values else None}"
        )
    return [name for name, _ in items]


def select_source_layer(adata, logger, tag):
    """Prefer raw/counts layers when present."""
    layer_used = "X"
    if hasattr(adata, "layers") and adata.layers:
        available = list(adata.layers.keys())
        logger.info(f"{tag} layers: {available}")
        if "raw" in available:
            adata.X = adata.layers["raw"].copy()
            layer_used = "raw"
        elif "counts" in available:
            adata.X = adata.layers["counts"].copy()
            layer_used = "counts"
    logger.info(f"{tag} using layer: {layer_used}")
    return adata, layer_used


def _strip_probe_suffix(name: str) -> str:
    import re

    return re.sub(r"([-_]\d+)$", "", str(name).strip())


def resolve_protein_name(raw_name, adt_align_dict, adt_token_dict):
    """Map a raw ADT feature name onto the current token dictionary."""
    raw_name = str(raw_name).strip()
    candidates = [raw_name]

    if raw_name in TONSIL_ADDONS_PROTEIN_MAP:
        candidates.append(TONSIL_ADDONS_PROTEIN_MAP[raw_name])
    if raw_name in adt_align_dict:
        candidates.append(adt_align_dict[raw_name])

    stripped = _strip_probe_suffix(raw_name)
    if stripped != raw_name:
        candidates.append(stripped)
        if stripped in TONSIL_ADDONS_PROTEIN_MAP:
            candidates.append(TONSIL_ADDONS_PROTEIN_MAP[stripped])
        if stripped in adt_align_dict:
            candidates.append(adt_align_dict[stripped])

    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if cand in adt_token_dict:
            return cand
        mapped = adt_align_dict.get(cand, cand)
        if mapped in adt_token_dict:
            return mapped
    return None


def looks_preprocessed_rna(adata_rna):
    return "X_binned" in getattr(adata_rna, "layers", {})


def looks_preprocessed_adt(adata_protein, adt_token_dict):
    return adata_protein.var_names.tolist() == ordered_token_names(adt_token_dict)


def looks_preprocessed(adata_rna, adata_protein, adt_token_dict):
    """Heuristic: RNA already has X_binned and ADT already matches vocab width."""
    return looks_preprocessed_rna(adata_rna) and looks_preprocessed_adt(adata_protein, adt_token_dict)


def preprocess_rna_adata(adata, species, human_mouse_align, vocab_temp, config, logger, tag="RNA"):
    adata = adata.copy()
    adata, layer_used = select_source_layer(adata, logger, tag)

    duplicated = adata.var_names.duplicated(keep="first")
    if duplicated.sum() > 0:
        logger.warning(f"{tag}: removing {int(duplicated.sum())} duplicated genes")
        adata = adata[:, ~duplicated].copy()

    if species == "mouse":
        logger.info(f"{tag}: aligning mouse gene names to human")
        adata.var = adata.var.rename(index=human_mouse_align)
        adata.var_names = adata.var.index

    adata.var["gene_name"] = adata.var_names.tolist()
    adata.var["id_in_vocab"] = [1 if g in vocab_temp else -1 for g in adata.var["gene_name"]]
    before = adata.n_vars
    adata = adata[:, adata.var["id_in_vocab"] >= 0].copy()
    logger.info(f"{tag}: vocab gene filter {before} -> {adata.n_vars}")

    if "X_binned" not in adata.layers:
        preprocessor = Preprocessor(
            use_key="X",
            filter_gene_by_counts=False,
            filter_cell_by_counts=False,
            normalize_total=1e4,
            result_normed_key="X_normed",
            log1p=True,
            result_log1p_key="X_log1p",
            subset_hvg=False,
            binning=int(config.get("n_bins", 51)),
            result_binned_key="X_binned",
        )
        logger.info(f"{tag}: running scgpt Preprocessor (normalize/log1p/binning)")
        preprocessor(adata, batch_key=None)
    else:
        logger.info(f"{tag}: X_binned already present, skip RNA preprocessor")

    adata.var["gene_name"] = adata.var_names.tolist()
    logger.info(f"{tag}: done, shape={adata.shape}, layer={layer_used}")
    return adata


def preprocess_adt_adata(adata_protein, adt_align_dict, adt_token_dict, logger, tag="ADT"):
    adata_protein = adata_protein.copy()
    adata_protein, layer_used = select_source_layer(adata_protein, logger, tag)

    # Align raw names -> vocab names (including reserved-slot new proteins).
    rename_map = {}
    kept_raw = []
    unresolved = []
    for raw_name in adata_protein.var_names.tolist():
        resolved = resolve_protein_name(raw_name, adt_align_dict, adt_token_dict)
        if resolved is None:
            unresolved.append(raw_name)
            continue
        rename_map[raw_name] = resolved
        kept_raw.append(raw_name)

    if unresolved:
        logger.warning(f"{tag}: drop {len(unresolved)} unmatched proteins: {unresolved}")
    if not kept_raw:
        raise ValueError(f"{tag}: no proteins could be mapped into token dict")

    adata_protein = adata_protein[:, kept_raw].copy()
    adata_protein.var = adata_protein.var.rename(index=rename_map)
    adata_protein.var_names = adata_protein.var.index

    duplicated = adata_protein.var_names.duplicated(keep="first")
    if duplicated.sum() > 0:
        logger.warning(f"{tag}: removing {int(duplicated.sum())} duplicated proteins after rename")
        adata_protein = adata_protein[:, ~duplicated].copy()

    logger.info(f"{tag}: normalize_total / log1p / scale")
    sc.pp.normalize_total(adata_protein)
    sc.pp.log1p(adata_protein)
    sc.pp.scale(adata_protein)

    gene_name = ordered_token_names(adt_token_dict)
    matched = set(adata_protein.var_names) & set(gene_name)
    logger.info(
        f"{tag}: matched {len(matched)} / observed {adata_protein.n_vars} "
        f"into vocab size {len(gene_name)}"
    )
    if not matched:
        raise ValueError(f"{tag}: no proteins overlap with token dict after alignment")

    values = np.zeros((adata_protein.n_obs, len(gene_name)), dtype=np.float32)
    src = adata_protein.X.toarray() if sp.issparse(adata_protein.X) else np.asarray(adata_protein.X)
    name_to_idx = {name: i for i, name in enumerate(gene_name)}
    for name in matched:
        values[:, name_to_idx[name]] = np.asarray(src[:, adata_protein.var_names == name]).reshape(-1)

    new_adata = ad.AnnData(
        values,
        obs=adata_protein.obs.copy(),
        var=pd.DataFrame(index=gene_name),
    )
    new_adata.uns["matched_proteins"] = sorted(matched)
    new_adata.uns["source_layer"] = layer_used
    logger.info(f"{tag}: done, shape={new_adata.shape}, matched={sorted(matched)}")
    return new_adata


def our_step_preprocess(
    adata,
    adata_protein,
    species,
    human_mouse_align,
    vocab_temp,
    adt_align_dict,
    adt_token_dict,
    logger,
    config=None,
    do_preprocess=True,
):
    """
    Inline RNA+ADT preprocessing for raw h5ad inputs.

    RNA and ADT are checked independently so a preprocessed ADT is not
    re-normalized when RNA still needs preprocessing (and vice versa).
    """
    config = config or {"n_bins": 51}

    if do_preprocess:
        if looks_preprocessed_rna(adata):
            logger.info("RNA already has X_binned; skip RNA preprocessor")
        else:
            logger.info("Detected raw RNA; running inline RNA preprocessing")
            adata = preprocess_rna_adata(
                adata, species, human_mouse_align, vocab_temp, config, logger, tag="RNA"
            )

        if looks_preprocessed_adt(adata_protein, adt_token_dict):
            logger.info(
                f"ADT already matches vocab width ({adata_protein.n_vars}); skip ADT preprocessor"
            )
        else:
            logger.info("Detected raw ADT; running inline ADT preprocessing")
            adata_protein = preprocess_adt_adata(
                adata_protein, adt_align_dict, adt_token_dict, logger, tag="ADT"
            )
    else:
        logger.info("Using preprocessed inputs (--skip_preprocess); only intersecting cells")

    if not adata.obs_names.is_unique or not adata_protein.obs_names.is_unique:
        raise ValueError("RNA and ADT must each have unique spot IDs.")
    common_obs = adata.obs_names.intersection(adata_protein.obs_names)
    if common_obs.empty:
        raise ValueError("RNA and ADT have no spot IDs in common.")
    logger.info(
        f"Common cells: {len(common_obs)} "
        f"(RNA={adata.n_obs}, ADT={adata_protein.n_obs})"
    )
    adata = adata[common_obs].copy()
    adata_protein = adata_protein[common_obs].copy()
    return adata, adata_protein

def load_eval_target_proteins(path, logger=None, rank=0):
    """Load evaluation target protein names from a text/tsv assignment file."""
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"eval target protein file not found: {path}")

    if path.suffix.lower() in {".tsv", ".csv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        name_col = None
        for candidate in ("protein_name", "Protein Name", "protein name", "name", "var_names"):
            if candidate in df.columns:
                name_col = candidate
                break
        if name_col is None:
            # fall back to first column
            name_col = df.columns[0]
        names = [str(x).strip() for x in df[name_col].tolist() if str(x).strip()]
    else:
        names = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    names = [n for n in names if n.lower() not in {"nan", "none", "protein_name"}]
    if logger is not None and is_main_process(rank):
        logger.info(f"Loaded {len(names)} eval target proteins from {path}")
    return names


def resolve_eval_target_proteins(adata_selected, eval_target_protein_file, adt_token_dict, logger=None, rank=0):
    """Prefer explicit new-protein list; otherwise use selected ADT var names."""
    if eval_target_protein_file:
        targets = load_eval_target_proteins(eval_target_protein_file, logger=logger, rank=rank)
    elif adata_selected is not None:
        targets = list(adata_selected.var_names)
        if logger is not None and is_main_process(rank):
            logger.info(f"Using {len(targets)} held-out proteins from test_adt_file_selected")
    else:
        targets = []
        if logger is not None and is_main_process(rank):
            logger.warning("No eval target proteins provided; metrics will be empty")

    missing = [name for name in targets if name not in adt_token_dict]
    if missing and logger is not None and is_main_process(rank):
        logger.warning(f"{len(missing)} eval target proteins missing from token dict: {missing[:10]}")
    targets = [name for name in targets if name in adt_token_dict]
    return targets

def subset_spatial_coords(spatial_coords, indices):
    if spatial_coords is None:
        return None
    return spatial_coords[indices]


def attach_spatial_to_data_pt(
    data_pt,
    spatial_coords,
    spatial_k=6,
    logger=None,
    split_name="data",
):
    """Attach spatial coords, cell indices, and build a **global** kNN index.

    Returns:
        data_pt: updated dict (includes ``spatial`` and ``cell_idx``)
        knn_idx: LongTensor [N, k] or None
    """
    if spatial_coords is None:
        if logger is not None:
            logger.warning(
                f"No spatial coordinates for {split_name}; Spatial GCN will be skipped for this split."
            )
        return data_pt, None
    n_cells = data_pt["gene_ids"].shape[0]
    if spatial_coords.shape[0] != n_cells:
        raise ValueError(
            f"spatial coords N={spatial_coords.shape[0]} != {split_name} cells N={n_cells}"
        )
    data_pt = dict(data_pt)
    data_pt["spatial"] = spatial_coords.float()
    data_pt["cell_idx"] = torch.arange(n_cells, dtype=torch.long)
    knn_idx = build_global_knn_index(spatial_coords, k=spatial_k)
    if logger is not None:
        logger.info(
            f"Attached spatial coords to {split_name}: shape={tuple(spatial_coords.shape)}; "
            f"global kNN index shape={tuple(knn_idx.shape)} (k={spatial_k})"
        )
    return data_pt, knn_idx


def prepare_spatial_expanded_batch(
    batch_data,
    full_data_pt,
    knn_idx,
    device,
    use_spatial_gcn=True,
    num_hops=1,
):
    """Expand a mini-batch with global kNN neighbors and build subgraph adj.

    Returns:
        batch_data: possibly expanded feature dict (CPU tensors)
        spatial_adj: [M, M] on ``device``, or None
        seed_positions: LongTensor [B] indexing seed cells in expanded batch, or None
    """
    if (
        not use_spatial_gcn
        or knn_idx is None
        or full_data_pt is None
        or "cell_idx" not in batch_data
    ):
        return batch_data, None, None

    seed_idx = batch_data["cell_idx"].detach().to(dtype=torch.long, device="cpu").view(-1)
    expanded_idx = expand_indices_with_neighbors(seed_idx, knn_idx, num_hops=num_hops)
    seed_pos = seed_positions_in_expanded(seed_idx, expanded_idx)

    expanded_batch = {}
    for key, value in full_data_pt.items():
        if key == "cell_idx":
            expanded_batch[key] = expanded_idx
        else:
            expanded_batch[key] = value[expanded_idx]

    spatial_adj = build_subgraph_adj_from_knn(expanded_idx, knn_idx, self_loop=True).to(device)
    return expanded_batch, spatial_adj, seed_pos


def select_seed_outputs(seed_pos, *tensors):
    """Keep only seed-cell rows after neighbor expansion. ``seed_pos`` None => identity."""
    if seed_pos is None:
        return tensors if len(tensors) > 1 else tensors[0]
    seed_pos = seed_pos.to(tensors[0].device)
    out = tuple(t[seed_pos] for t in tensors)
    return out if len(out) > 1 else out[0]

def tokenize_protein(data, max_proteins=MAX_PROTEIN_SLOTS, target_pad_value=-1):
    adt_values = data.X.toarray() if scipy.sparse.issparse(data.X) else data.X
    adt_values = torch.from_numpy(adt_values).float()
    num_observed_proteins = adt_values.shape[1]
    if num_observed_proteins > max_proteins:
        raise ValueError(f"ADT has {num_observed_proteins} proteins, larger than max_proteins={max_proteins}")

    padded_values = torch.zeros(adt_values.shape[0], max_proteins, dtype=adt_values.dtype)
    padded_values[:, :num_observed_proteins] = adt_values
    target_values = padded_values.clone()
    target_values[:, num_observed_proteins:] = target_pad_value
    protein_valid_mask = torch.zeros(adt_values.shape[0], max_proteins, dtype=torch.bool)
    protein_valid_mask[:, :num_observed_proteins] = True
    protein_id = torch.arange(0, max_proteins)
    result = {"proteins": [], "values": [], "target_values": [], "protein_valid_mask": []}
    for i in range(len(adt_values)):
        values = padded_values[i]
        result["values"].append(values)
        result["target_values"].append(target_values[i])
        result["proteins"].append(protein_id)
        result["protein_valid_mask"].append(protein_valid_mask[i])
    result["proteins"] = torch.stack(result["proteins"])
    result["values"] = torch.stack(result["values"])
    result["target_values"] = torch.stack(result["target_values"])
    result["protein_valid_mask"] = torch.stack(result["protein_valid_mask"])
    return result

# 训练数据准备
def prepare_data(tokenized_gene, tokenized_protein, species, mask_ratio_gene, mask_ratio_protein, mask_value_gene=-1, pad_value_gene=-2, mask_value_protein=-1, pad_value_protein=0):
    # Mask gene
    masked_values_gene = random_mask_value(tokenized_gene["values"],
        mask_ratio=mask_ratio_gene,
        mask_value=mask_value_gene,
        pad_value=pad_value_gene)
    # Mask protein
    masked_values_protein = random_mask_value(tokenized_protein["values"],
        mask_ratio=mask_ratio_protein,
        mask_value=mask_value_protein,
        pad_value=pad_value_protein
    )
    # record gene
    input_gene_ids = tokenized_gene["genes"]
    input_gene_values = masked_values_gene
    target_gene_values = tokenized_gene["values"]

    # record protein
    input_protein_id = tokenized_protein["proteins"]
    target_protein_values = tokenized_protein["target_values"]
    protein_valid_mask = tokenized_protein["protein_valid_mask"]
    masked_values_protein = masked_values_protein.masked_fill(~protein_valid_mask, pad_value_protein)
    input_protein_values = masked_values_protein

    species_values = torch.zeros_like(target_gene_values).to(input_gene_ids.dtype) if species == "human" else torch.ones_like(target_gene_values).to(input_gene_ids.dtype)

    train_data_pt = {
        "gene_ids": input_gene_ids,
        "gene_values": input_gene_values,
        "target_gene_values": target_gene_values,
        "protein_ids": input_protein_id,
        "protein_values":input_protein_values,
        "target_protein_values":target_protein_values,
        "protein_valid_mask": protein_valid_mask,
        "species_values": species_values
    }
    return train_data_pt

#测试数据准备
def prepare_data_eval(
    tokenized_gene,
    tokenized_protein,
    target_protein_names,
    species,
    adt_token_dict,
    mask_value_gene=-1,
    pad_value_gene=-2,
    mask_value_protein=-1,
    pad_value_protein=0,
):
    """
    为评估准备数据，将目标蛋白质（通常是新扩展蛋白）设为 mask。
    
    Args:
        tokenized_gene: 基因的tokenized数据
        tokenized_protein: 蛋白质的tokenized数据  
        target_protein_names: 评估目标蛋白质名称列表
        species: 物种信息
        adt_token_dict: 蛋白质token字典，用于查询蛋白质名称 -> vocab_id
        mask_value_gene: 基因掩码值
        pad_value_gene: 基因填充值
        mask_value_protein: 蛋白质掩码值
        pad_value_protein: 蛋白质填充值
    
    Returns:
        eval_data_pt: 评估用的数据字典
        held_out_proteins: 实际被 mask 的目标蛋白集合
    """
    
    # 对于基因数据，不进行掩码
    input_gene_ids = tokenized_gene["genes"]
    input_gene_values = tokenized_gene["values"]  # 不掩码基因
    target_gene_values = tokenized_gene["values"]
    
    # 对于蛋白质数据，创建特定的掩码
    input_protein_ids = tokenized_protein["proteins"]
    target_protein_values = tokenized_protein["target_values"]
    protein_valid_mask = tokenized_protein["protein_valid_mask"]
    
    held_out_proteins = [name for name in target_protein_names if name in adt_token_dict]
    
    # 创建蛋白质掩码 - 克隆目标值
    input_protein_values = target_protein_values.clone()
    
    # 将目标蛋白质位置设为 mask 值（使用真实 vocab_id，而不是 enumerate）
    for protein_name in held_out_proteins:
        protein_idx = int(adt_token_dict[protein_name])
        input_protein_values[:, protein_idx] = mask_value_protein
    
    # 设置species值
    species_values = torch.zeros_like(target_gene_values).to(input_gene_ids.dtype) if species == "human" else torch.ones_like(target_gene_values).to(input_gene_ids.dtype)
    
    eval_data_pt = {
        "gene_ids": input_gene_ids,
        "gene_values": input_gene_values,
        "target_gene_values": target_gene_values,
        "protein_ids": input_protein_ids,
        "protein_values": input_protein_values,
        "target_protein_values": target_protein_values,
        "protein_valid_mask": protein_valid_mask,
        "species_values": species_values
    }
    
    return eval_data_pt, held_out_proteins


# 数据集类
class SeqDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data["gene_ids"].shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.data.items()}
        if "cell_idx" not in self.data:
            item["cell_idx"] = torch.tensor(idx, dtype=torch.long)
        return item

# 数据加载器准备
def prepare_dataloader(data_pt, batch_size, shuffle=False, intra_domain_shuffle=False, drop_last=False, num_workers=0, distributed=False):
    dataset = SeqDataset(data_pt)
    sampler = None
    
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=False)
        shuffle = False  # 使用DistributedSampler时，DataLoader的shuffle应该为False
    
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler
    )
    return data_loader

def load_and_preprocess_data(
    rna_file,
    adt_file,
    species,
    human_mouse_align,
    vocab_temp,
    adt_align_dict,
    adt_token_dict,
    config,
    logger,
    skip_preprocess=False,
    spatial_file=None,
):
    logger.info(f"Loading RNA data from {rna_file} and ADT data from {adt_file}")
    adata = sc.read_h5ad(rna_file)
    adata_protein = sc.read_h5ad(adt_file)

    logger.info("Running RNA/ADT preprocess (or intersecting cells if already processed)...")
    adata, adata_protein = our_step_preprocess(
        adata,
        adata_protein,
        species,
        human_mouse_align,
        vocab_temp,
        adt_align_dict,
        adt_token_dict,
        logger,
        config=config,
        do_preprocess=not skip_preprocess,
    )
    logger.info("Finished RNA/ADT preprocess / cell intersection")

    adata.var.set_index(adata.var.index, inplace=True)
    adata.var["gene_name"] = adata.var.index.tolist()

    spatial_adata = None
    if spatial_file:
        logger.info(f"Loading spatial coordinates from {spatial_file}")
        spatial_adata = sc.read_h5ad(spatial_file)

    spatial_coords = None
    try:
        spatial_coords = extract_spatial_coords(adata, spatial_adata=spatial_adata, logger=logger)
        if spatial_coords is None and "spatial" in adata_protein.obsm:
            spatial_coords = extract_spatial_coords(
                adata_protein, spatial_adata=None, logger=logger
            )
        if spatial_coords is not None:
            logger.info(f"Loaded spatial coords with shape {tuple(spatial_coords.shape)}")
        else:
            logger.warning(
                "No obsm['spatial'] found in RNA/ADT or spatial_file; "
                "Spatial GCN will be inactive for this split."
            )
    except Exception as e:
        logger.warning(f"Failed to load spatial coordinates: {e}")
        spatial_coords = None

    all_counts = (
        adata.layers["X_binned"].toarray()
        if sp.issparse(adata.layers["X_binned"])
        else adata.layers["X_binned"]
    )
    genes = adata.var["gene_name"].tolist()
    return adata, adata_protein, all_counts, genes, spatial_coords
