"""Load and run scExpressor, and write prediction and evaluation outputs."""

import json
import logging
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy.sparse import issparse
from scipy.stats import pearsonr
from scgpt.tokenizer import tokenize_and_pad_batch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .adt_decoder import ADTDecoder
from .rna_encoder import RNAEncoder


LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(__file__).resolve().with_name("model_config.json")


class ScExpressor(nn.Module):
    """Combine the encoder and decoder using the published checkpoint keys."""

    def __init__(self, rna_encoder, adt_decoder):
        super().__init__()
        self.rna_model = rna_encoder
        self.adt_model = adt_decoder


def load_model(checkpoint, config, assets, vocabulary, protein_vocabulary, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = RNAEncoder(
        len(vocabulary), vocab=vocabulary,
        human_embedding_weight=state["rna_model.human_species_embedding.emb.weight"],
        mouse_embedding_weight=state["rna_model.mouse_species_embedding.emb.weight"],
        **config["rna"],
    )
    decoder = ADTDecoder(
        protein_name_to_idx=protein_vocabulary,
        ppi_edges_file=assets["ppi_edges"],
        **config["adt"],
    )
    model = ScExpressor(encoder, decoder)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_target_names(path, name_mapping):
    """Read the measured protein names stored in an original ADT file."""
    selected = ad.read_h5ad(path, backed="r")
    try:
        return list(dict.fromkeys(name_mapping.get(name, name) for name in selected.var_names))
    finally:
        selected.file.close()


def tokenize_protected_genes(counts, gene_ids, protected, max_len, cls_id, pad_id, pad_value):
    """Keep protected genes in the sequence, including zero-expression entries."""
    slots = max_len - 1
    if protected.sum() > slots:
        raise ValueError("The protected genes exceed the available RNA sequence length.")
    genes = np.full((counts.shape[0], max_len), pad_id, dtype=np.int64)
    values = np.full((counts.shape[0], max_len), pad_value, dtype=np.float32)
    genes[:, 0] = cls_id
    values[:, 0] = 0

    for index, row in enumerate(counts):
        columns = np.flatnonzero((row != 0) | protected)
        if columns.size > slots:
            required = columns[protected[columns]]
            remaining = slots - required.size
            if remaining:
                other = columns[~protected[columns]]
                sampled = np.random.choice(other, remaining, replace=False)
                columns = np.sort(np.concatenate((required, sampled)))
            else:
                columns = required
        stop = 1 + columns.size
        genes[index, 1:stop] = gene_ids[columns]
        values[index, 1:stop] = row[columns]

    return {"genes": torch.from_numpy(genes), "values": torch.from_numpy(values)}


def tokenize_rna(rna, config, vocabulary, *, protected_genes=None):
    counts = rna.layers["X_binned"]
    if issparse(counts):
        counts = counts.toarray()
    pad_token = config["rna"]["pad_token"]
    gene_ids = np.array([vocabulary.get(name, vocabulary[pad_token]) for name in rna.var_names], dtype=int)
    max_len = config["inference"]["max_gene_sequence_length"]
    pad_value = config["inference"]["pad_value"]
    if protected_genes is not None:
        protected = rna.var_names.isin(protected_genes)
        if protected.any():
            return tokenize_protected_genes(
                counts, gene_ids, protected, max_len, vocabulary["<cls>"], vocabulary[pad_token], pad_value,
            )
    return tokenize_and_pad_batch(
        counts, gene_ids, max_len=max_len, vocab=vocabulary, pad_token=pad_token,
        pad_value=pad_value, append_cls=True, include_zero_gene=False,
    )


def make_prediction_loader(rna, protein_values, config, vocabulary, *, protected_genes=None):
    tokenized = tokenize_rna(rna, config, vocabulary, protected_genes=protected_genes)
    dataset = TensorDataset(tokenized["genes"], tokenized["values"], protein_values)
    return DataLoader(dataset, batch_size=config["inference"]["batch_size"], pin_memory=True)


def prepare_data(
    rna_file, adt_file, target_adt_file, config, vocabulary, protein_names, name_mapping, *, protected_genes=None,
):
    rna = ad.read_h5ad(rna_file)
    adt = ad.read_h5ad(adt_file) if adt_file else None
    targets = load_target_names(target_adt_file, name_mapping) if adt is not None else protein_names
    protein_index = {name: index for index, name in enumerate(protein_names)}
    targets = [name for name in targets if name in protein_index]
    if not targets:
        raise ValueError("No target protein names match the model vocabulary.")

    if adt is not None:
        cells = rna.obs_names.intersection(adt.obs_names)
        rna = rna[cells]
        adt = adt[cells, protein_names]
    if not rna.n_obs:
        raise ValueError("No RNA cells are available for inference.")

    mask_value = config["inference"]["adt_mask_value"]
    truth = None
    if adt is None:
        protein_values = torch.full((rna.n_obs, len(protein_names)), mask_value, dtype=torch.float32)
    else:
        values = adt.X.toarray() if issparse(adt.X) else adt.X
        truth = torch.from_numpy(np.asarray(values)).float()
        protein_values = truth.clone()
        protein_values[:, [protein_index[name] for name in targets]] = mask_value

    loader = make_prediction_loader(rna, protein_values, config, vocabulary, protected_genes=protected_genes)
    return loader, truth, targets, rna.obs_names.tolist()


@torch.no_grad()
def predict(model, loader, device, pad_id, protein_count, save_embeddings, *, protein_indices=None):
    predictions = []
    embeddings = []
    protein_ids = torch.arange(protein_count, device=device)
    if protein_indices is not None:
        protein_indices = torch.as_tensor(protein_indices, dtype=torch.long, device=device)
    for step, (genes, values, proteins) in enumerate(loader, start=1):
        genes = genes.to(device)
        padding = genes.eq(pad_id)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            rna_embedding = model.rna_model(genes, values.to(device), padding)
            cross_embedding, prediction = model.adt_model(
                protein_ids.expand(genes.shape[0], -1), proteins.to(device), rna_embedding, padding
            )
        if protein_indices is not None:
            prediction = prediction.index_select(1, protein_indices)
            if save_embeddings:
                cross_embedding = cross_embedding.index_select(1, protein_indices)
        predictions.append(prediction.cpu())
        if save_embeddings:
            embeddings.append(cross_embedding.cpu())
        if step % 1000 == 0:
            LOGGER.info("Processed %d of %d batches", step, len(loader))
    return torch.cat(predictions), torch.cat(embeddings) if save_embeddings else None


def save_evaluation(output_dir, predictions, truth, targets, protein_names):
    protein_index = {name: index for index, name in enumerate(protein_names)}
    scores = {}
    for name in targets:
        index = protein_index[name]
        actual, predicted = truth[:, index], predictions[:, index]
        score = pearsonr(actual, predicted)[0] if len(np.unique(actual)) > 1 and len(np.unique(predicted)) > 1 else np.nan
        scores[name] = float(score)
    valid = [score for score in scores.values() if not np.isnan(score)]
    mean_pearson = np.mean(valid) if valid else np.nan
    summary = f"Mean Pearson: {mean_pearson:.4f}"
    lines = [summary, "Per-protein Pearson correlations:"]
    lines.extend(f"  {name}: {score:.4f}" for name, score in scores.items())
    (output_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "protein_pearson_scores.json").write_text(json.dumps(scores, indent=4), encoding="utf-8")
    torch.save(truth, output_dir / "adt_ground_truth.pt")
    LOGGER.info("%s", summary)


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    assets = {key: path.resolve().parent / value for key, value in config["assets"].items()}
    vocabulary = json.loads(assets["gene_vocabulary"].read_text(encoding="utf-8"))
    for token in (config["rna"]["pad_token"], "<cls>", "<eoc>"):
        vocabulary.setdefault(token, len(vocabulary))
    with assets["adt_vocabulary"].open("rb") as handle:
        protein_vocabulary = pickle.load(handle)
    return config, assets, vocabulary, protein_vocabulary


def load_name_mapping(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_predictions(output_dir, predictions, embeddings, cells, protein_names):
    torch.save(predictions, output_dir / "adt_predictions.pt")
    labels = {"cells": cells, "proteins": protein_names}
    (output_dir / "prediction_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    if embeddings is not None:
        torch.save(embeddings, output_dir / "adt_cross_embeddings.pt")
