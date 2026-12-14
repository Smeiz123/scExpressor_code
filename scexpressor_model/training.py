"""Fine-tuning utilities shared by the scExpressor workflows."""

import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy.sparse import issparse
from scgpt.loss import masked_mse_loss
from scgpt.tokenizer import random_mask_value
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from .pipeline import tokenize_rna


LOGGER = logging.getLogger(__name__)
DEFAULT_TRAINING_CONFIG = Path(__file__).resolve().with_name("training_config.json")


def load_training_config(path):
    training = json.loads(path.read_text(encoding="utf-8"))
    if training["epochs"] < 1 or training["batch_size"] < 1:
        raise ValueError("The training config must specify at least one epoch and a positive batch size.")
    return training


def prepare_training(
    rna_file, adt_file, model_config, training, vocabulary, protein_names, *, protected_genes=None,
):
    rna = ad.read_h5ad(rna_file)
    adt = ad.read_h5ad(adt_file)
    cells = rna.obs_names.intersection(adt.obs_names)
    if cells.empty:
        raise ValueError("Reference RNA and ADT have no cells in common.")
    rna = rna[cells]
    adt = adt[cells, protein_names]
    matrix = adt.X.toarray() if issparse(adt.X) else adt.X
    proteins = torch.from_numpy(np.asarray(matrix)).float()
    return make_training_loader(rna, proteins, model_config, training, vocabulary, protected_genes=protected_genes)


def make_training_loader(rna, proteins, model_config, training, vocabulary, *, protein_truth=None, protected_genes=None):
    """Randomly mask paired inputs and train against observed or supplied ADT labels."""
    tokens = tokenize_rna(rna, model_config, vocabulary, protected_genes=protected_genes)
    masked_genes = random_mask_value(
        tokens["values"], mask_ratio=training["gene_mask_ratio"],
        mask_value=-1, pad_value=model_config["inference"]["pad_value"],
    )
    masked_proteins = random_mask_value(
        proteins, mask_ratio=training["protein_mask_ratio"], mask_value=-1, pad_value=0,
    )
    if protein_truth is None:
        protein_truth = proteins
    dataset = TensorDataset(tokens["genes"], masked_genes, tokens["values"], masked_proteins, protein_truth)
    # Preserve the benchmark's epoch-dependent single-replica shuffle.
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True)
    return DataLoader(dataset, batch_size=training["batch_size"], sampler=sampler, pin_memory=True)


def quantile_loss(predictions, truth, mask):
    quantiles = predictions.new_tensor(
        [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95], dtype=torch.float32
    )
    difference = predictions - truth[:, :, None]
    over = difference.detach() > 0
    weight = over * (1 - quantiles) + ~over * quantiles
    mask = mask.float()
    return ((difference.abs() * weight).sum(dim=2) * mask).sum() / mask.sum()


def train_epoch(model, loader, optimizer, device, pad_id, protein_count):
    model.train()
    protein_ids = torch.arange(protein_count, device=device)
    loss_sum = 0.0
    for step, batch in enumerate(loader, start=1):
        ids, genes, gene_truth, proteins, protein_truth = (value.to(device) for value in batch)
        padding = ids.eq(pad_id)
        gene_mask = genes.eq(-1)
        protein_mask = proteins.eq(-1)
        has_gene_targets = bool(gene_mask.any())
        has_protein_targets = bool(protein_mask.any())
        if not has_gene_targets and not has_protein_targets:
            continue
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            encoded = model.rna_model(ids, genes, padding)
            gene_predictions = model.rna_model.decoder(encoded)
            _, protein_predictions = model.adt_model(
                protein_ids.expand(ids.shape[0], -1), proteins, encoded, padding,
            )
        loss = 0.0
        if has_gene_targets:
            loss = 0.01 * masked_mse_loss(gene_predictions, gene_truth, gene_mask)
        if has_protein_targets:
            loss = (
                loss + 10 * masked_mse_loss(protein_predictions, protein_truth, protein_mask)
                + quantile_loss(protein_predictions.unsqueeze(-1), protein_truth, protein_mask)
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at training batch {step}.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item()
        if step % 10 == 0 or step == len(loader):
            LOGGER.info("Training batch %d/%d, mean loss %.6f", step, len(loader), loss_sum / step)


def fit_model(model, train_loader, query_loader, training, device, pad_id, protein_names):
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"], eps=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiplicativeLR(
        optimizer, lr_lambda=lambda _: training["learning_rate_decay"],
    )
    epochs = training["epochs"]
    for epoch in range(1, epochs + 1):
        LOGGER.info("Epoch %d/%d", epoch, epochs)
        train_loader.sampler.set_epoch(epoch)
        train_epoch(model, train_loader, optimizer, device, pad_id, len(protein_names))
        if epoch < epochs:
            # Match the CPU RNG draw used by the benchmark's per-epoch query iterator.
            iter(query_loader)
        scheduler.step()
    model.eval()
