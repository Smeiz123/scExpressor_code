"""Load the extensible checkpoint and select the protein representation."""

import os

import torch
from torch import nn

from .adt_decoder import BLIP_Pretrain
from .rna_encoder import TransformerModel
from .runtime import is_main_process


def expand_protein_name_to_idx(protein_name_to_idx, max_proteins):
    """Append reserved protein slots while preserving existing protein ids."""
    expanded = dict(protein_name_to_idx)
    used = set(expanded.values())
    for idx in range(max_proteins):
        if idx not in used:
            expanded[f"__reserved_protein_{idx}"] = idx
    return expanded

def load_saprot_alignment(file_path, max_proteins, logger=None, rank=0):
    if not file_path or not os.path.exists(file_path):
        if logger is not None and is_main_process(rank):
            logger.warning(f"SaProt alignment file not found: {file_path}. SaProt projector will use no proteins.")
        return None, None, 1280

    aligned = torch.load(file_path, map_location="cpu")
    saprot_full = aligned["saprot_full"].float()
    has_saprot = aligned["has_saprot"].bool()
    saprot_dim = int(saprot_full.shape[1])

    if saprot_full.shape[0] > max_proteins:
        saprot_full = saprot_full[:max_proteins]
        has_saprot = has_saprot[:max_proteins]
    elif saprot_full.shape[0] < max_proteins:
        pad_rows = max_proteins - saprot_full.shape[0]
        saprot_full = torch.cat([saprot_full, torch.zeros(pad_rows, saprot_dim)], dim=0)
        has_saprot = torch.cat([has_saprot, torch.zeros(pad_rows, dtype=torch.bool)], dim=0)

    if logger is not None and is_main_process(rank):
        logger.info(
            f"Loaded SaProt alignment from {file_path}; "
            f"shape={tuple(saprot_full.shape)}, matched={int(has_saprot.sum())}"
        )
    return saprot_full, has_saprot, saprot_dim


def _is_saprot_alignment_key(key: str) -> bool:
    return key.rsplit(".", 1)[-1] in {"saprot_full", "has_saprot"}


def apply_saprot_alignment(module, saprot_full, has_saprot, logger=None, rank=0):
    """Write ``--saprot_embedding_file`` back after checkpoint load.

    Checkpoints such as SaProt_3.2M.pt already contain ``saprot_full`` /
    ``has_saprot`` with shape (500, 1280). A naive load would replace the
    expanded table (including new-protein slots 387-394) with the previous
    stage's empty rows. Original vocab rows in that checkpoint match the
    expanded file; only the new slots need the file.
    """
    if saprot_full is None or has_saprot is None:
        if logger is not None and is_main_process(rank):
            logger.warning("No SaProt alignment tensors to restore; skipping.")
        return
    saprot_full = saprot_full.detach().float().contiguous()
    has_saprot = has_saprot.detach().bool().contiguous()
    applied = []
    for name, buf in module.named_buffers():
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "saprot_full":
            if tuple(buf.shape) != tuple(saprot_full.shape):
                raise ValueError(
                    f"{name} shape {tuple(buf.shape)} != file alignment {tuple(saprot_full.shape)}"
                )
            buf.copy_(saprot_full.to(device=buf.device, dtype=buf.dtype))
            applied.append(name)
        elif leaf == "has_saprot":
            if tuple(buf.shape) != tuple(has_saprot.shape):
                raise ValueError(
                    f"{name} shape {tuple(buf.shape)} != file alignment {tuple(has_saprot.shape)}"
                )
            buf.copy_(has_saprot.to(device=buf.device, dtype=torch.bool))
            applied.append(name)
    if logger is not None and is_main_process(rank):
        matched = int(has_saprot.sum())
        new_l2 = saprot_full[387:395].norm(dim=1).tolist() if saprot_full.shape[0] >= 395 else []
        logger.info(
            f"Restored SaProt alignment from --saprot_embedding_file onto {applied}; "
            f"has_saprot={matched}/{has_saprot.numel()}"
        )
        if new_l2:
            logger.info(f"Reserved slots 387-394 L2 after restore: {[round(x, 4) for x in new_l2]}")


def load_state_dict_flexible(module, state_dict, logger=None, rank=0):
    """Load matching tensors and expand token embeddings when old checkpoints have fewer protein rows."""
    target_state = module.state_dict()
    new_state = target_state.copy()
    loaded, expanded, skipped = 0, 0, []
    skipped_alignment = []

    for key, value in state_dict.items():
        key = key.replace("module.", "", 1) if key.startswith("module.") else key
        if key not in target_state:
            skipped.append(key)
            continue
        if _is_saprot_alignment_key(key):
            skipped_alignment.append(key)
            continue

        target_value = target_state[key]
        if value.shape == target_value.shape:
            new_state[key] = value
            loaded += 1
        elif key.endswith("token_emb.weight") and value.ndim == 2 and target_value.ndim == 2:
            rows = min(value.shape[0], target_value.shape[0])
            cols = min(value.shape[1], target_value.shape[1])
            merged = target_value.clone()
            merged[:rows, :cols] = value[:rows, :cols]
            new_state[key] = merged
            expanded += 1
        else:
            skipped.append(key)

    module.load_state_dict(new_state, strict=False)
    if logger is not None and is_main_process(rank):
        logger.info(f"Flexible load: loaded={loaded}, expanded={expanded}, skipped={len(skipped)}")
        if skipped_alignment:
            logger.info(
                "Kept --saprot_embedding_file for: "
                + ", ".join(skipped_alignment)
            )
        for key in skipped[:20]:
            logger.info(f"Skipped checkpoint tensor: {key}")

class CombinedModel(nn.Module):
    def __init__(self, rna_model, adt_model):
        super(CombinedModel, self).__init__()
        self.rna_model = rna_model
        self.adt_model = adt_model
