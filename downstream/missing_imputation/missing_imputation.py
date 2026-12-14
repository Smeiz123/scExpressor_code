#!/usr/bin/env python3
"""Fine-tune scExpressor and recover missing entries in a measured ADT panel."""

import argparse
import json
import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy.stats import pearsonr
from scgpt.utils import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from preprocess.preprocess_protein import (
    IMPUTATION_MASK, add_missingness_arguments, get_simulation_settings, preprocess_adt_for_imputation,
)
from preprocess.process_gene import DEFAULT_PREPROCESSING, preprocess_rna
from scexpressor_model.pipeline import (
    DEFAULT_CONFIG, load_config, load_model, load_name_mapping, make_prediction_loader, predict, save_predictions,
)
from scexpressor_model.training import DEFAULT_TRAINING_CONFIG, fit_model, load_training_config, make_training_loader


LOGGER = logging.getLogger(__name__)


def save_evaluation(output_dir, predictions, truth, mask, protein_names):
    """Compare the predictions with complete ADT on the simulated entries."""
    masked_errors = predictions[mask].float() - truth[mask]
    rmse = masked_errors.square().mean().sqrt().item()
    scores = {}
    for index in torch.where(mask.any(dim=0))[0].tolist():
        selected = mask[:, index]
        actual = truth[selected, index].numpy()
        predicted = predictions[selected, index].float().numpy()
        score = None
        if np.unique(actual).size > 1 and np.unique(predicted).size > 1:
            score = float(pearsonr(actual, predicted).statistic)
        scores[protein_names[index]] = score

    valid = [score for score in scores.values() if score is not None]
    mean_pearson = f"{np.mean(valid):.4f}" if valid else "N/A"
    summary = f"Global RMSE: {rmse:.4f}, Mean Pearson: {mean_pearson}"
    lines = [summary, "Per-protein Pearson correlations:"]
    lines.extend(f"  {name}: {score:.4f}" if score is not None else f"  {name}: N/A" for name, score in scores.items())
    (output_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "protein_pearson_scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    torch.save(truth, output_dir / "adt_ground_truth.pt")
    LOGGER.info("%s", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("simulation", "recovery"))
    parser.add_argument("--rna", required=True, type=Path, help="RNA counts H5AD")
    parser.add_argument("--adt", required=True, type=Path, help="ADT counts H5AD")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--save-embeddings", action=argparse.BooleanOptionalAction, default=None)
    add_missingness_arguments(parser)
    args = parser.parse_args()

    for path in (args.rna, args.adt, args.checkpoint, args.model_config, args.training_config):
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be a new or empty directory.")
    if not torch.cuda.is_available():
        parser.error("Missing imputation requires a CUDA GPU with FlashAttention support.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "log.txt", mode="w")],
    )
    LOGGER.info("Mode: %s", args.mode)
    settings = get_simulation_settings(args)
    if args.mode == "simulation":
        LOGGER.info("Simulation settings: %s", settings)
    config, assets, genes, proteins = load_config(args.model_config)
    training = load_training_config(args.training_config)
    protein_names = list(proteins)
    mapping = load_name_mapping(assets["adt_name_mapping"])
    raw_rna, raw_adt = ad.read_h5ad(args.rna), ad.read_h5ad(args.adt)
    if not raw_rna.obs_names.is_unique or not raw_adt.obs_names.is_unique:
        parser.error("RNA and ADT cell IDs must be unique.")

    gene_vocabulary = json.loads(assets["gene_vocabulary"].read_text(encoding="utf-8"))
    rna = preprocess_rna(raw_rna, gene_vocabulary, **DEFAULT_PREPROCESSING)
    del raw_rna
    adt, full_adt = preprocess_adt_for_imputation(raw_adt, mapping, proteins, mode=args.mode, simulation_settings=settings)
    del raw_adt
    cells = rna.obs_names.intersection(adt.obs_names)
    if cells.empty:
        parser.error("RNA and ADT have no cells in common after preprocessing.")
    rna, adt = rna[cells], adt[cells].copy()
    mask = torch.from_numpy(adt.layers[IMPUTATION_MASK])
    if not mask.any():
        parser.error("No entries to impute in the paired cells.")
    if full_adt is not None:
        full_adt = full_adt[cells].copy()

    preprocessed = args.output_dir / "preprocessed"
    preprocessed.mkdir()
    rna.write_h5ad(preprocessed / "rna.h5ad")
    adt.write_h5ad(preprocessed / "observed_adt.h5ad")
    if full_adt is not None:
        full_adt.write_h5ad(preprocessed / "full_adt.h5ad")
    np.savez_compressed(
        args.output_dir / "imputation_mask.npz", mask=mask.numpy(),
        obs_names=np.asarray(cells, dtype=str), var_names=np.asarray(protein_names, dtype=str),
    )

    set_seed(config["inference"]["seed"])
    values = torch.from_numpy(adt.X).float()
    truth = torch.from_numpy(full_adt.X).float() if full_adt is not None else None
    train_loader = make_training_loader(rna, values, config, training, genes, protein_truth=truth)
    config["inference"]["batch_size"] = training["batch_size"]
    query_values = values.masked_fill(mask, config["inference"]["adt_mask_value"])
    query_loader = make_prediction_loader(rna, query_values, config, genes)
    del rna

    device = torch.device("cuda")
    pad_id = genes[config["rna"]["pad_token"]]
    model = load_model(args.checkpoint, config, assets, genes, proteins, device)
    LOGGER.info("Fine-tuning and imputing %d entries in %d paired cells", mask.sum(), len(cells))
    fit_model(model, train_loader, query_loader, training, device, pad_id, protein_names)
    torch.save(model.state_dict(), args.output_dir / "finetuned_model.pt")

    save_embeddings = args.save_embeddings if args.save_embeddings is not None else args.mode == "simulation"
    predictions, embeddings = predict(model, query_loader, device, pad_id, len(protein_names), save_embeddings)
    save_predictions(args.output_dir, predictions, embeddings, cells.tolist(), protein_names)
    del embeddings
    adt.X[mask.numpy()] = predictions[mask].float().numpy()
    adt.write_h5ad(args.output_dir / "imputed_adt.h5ad")
    if truth is not None:
        save_evaluation(args.output_dir, predictions, truth, mask, protein_names)


if __name__ == "__main__":
    main()
