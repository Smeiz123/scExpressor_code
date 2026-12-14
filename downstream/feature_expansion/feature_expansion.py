#!/usr/bin/env python3
"""Fine-tune on a measured ADT panel and predict additional proteins."""

import argparse
import json
import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scgpt.utils import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from preprocess.preprocess_protein import preprocess_adt
from preprocess.process_gene import DEFAULT_PREPROCESSING, preprocess_rna
from scexpressor_model.pipeline import (
    DEFAULT_CONFIG, load_config, load_model, load_name_mapping, load_target_names,
    make_prediction_loader, predict, save_evaluation, save_predictions,
)
from scexpressor_model.training import (
    DEFAULT_TRAINING_CONFIG, fit_model, load_training_config, prepare_training,
)


LOGGER = logging.getLogger(__name__)


def read_targets(path, mapping, vocabulary):
    """Read target names from a JSON list or an H5AD feature index."""
    if path.suffix == ".h5ad":
        names = load_target_names(path, mapping)
    else:
        names = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Target protein JSON must contain a list of nonempty protein names.")
        names = list(dict.fromkeys(mapping.get(name, name) for name in names))
    unknown = set(names) - vocabulary.keys()
    if not names or unknown:
        raise ValueError(f"Provide target proteins in the model vocabulary. Unknown names: {sorted(unknown)}")
    return names


def prepare_observed_adt(path, targets, mapping, vocabulary, simulation):
    """Subset raw counts to the observed panel before normalizing."""
    raw = ad.read_h5ad(path, backed="r")
    try:
        names = raw.var.rename(index=mapping).index
        target_columns = names.isin(targets)
        if simulation:
            missing = set(targets) - set(names)
            if missing:
                raise ValueError(f"Full-panel ADT lacks target columns: {sorted(missing)}")
        elif target_columns.any():
            raise ValueError(f"Prediction ADT contains target columns: {sorted(set(names[target_columns]))}")
        if not raw.obs_names.is_unique:
            raise ValueError("ADT cell IDs must be unique.")
        observed = raw[:, ~target_columns].to_memory()
    finally:
        raw.file.close()
    LOGGER.info("Preprocessing %d observed ADT features", observed.n_vars)
    return preprocess_adt(observed, mapping, vocabulary)


def read_ground_truth(full_adt_path, cells, targets, mapping, vocabulary):
    """Preprocess the full ADT panel and return target values in prediction order."""
    full_adt = preprocess_adt(ad.read_h5ad(full_adt_path), mapping, vocabulary)
    return torch.from_numpy(np.asarray(full_adt[cells, targets].X)).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("simulation", "prediction"))
    parser.add_argument("--rna", required=True, type=Path, help="Raw RNA H5AD")
    parser.add_argument("--adt", required=True, type=Path, help="Raw full-panel ADT in simulation or observed ADT in prediction")
    parser.add_argument("--target-proteins", required=True, type=Path, help="JSON list or H5AD containing target feature names")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    args = parser.parse_args()

    simulation = args.mode == "simulation"
    if not torch.cuda.is_available():
        parser.error("Feature expansion requires a CUDA GPU with FlashAttention support.")
    inputs = (args.rna, args.adt, args.target_proteins, args.checkpoint, args.model_config, args.training_config)
    for path in inputs:
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be a new or empty directory.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "log.txt", mode="w")],
    )
    config, assets, genes, proteins = load_config(args.model_config)
    training = load_training_config(args.training_config)
    mapping = load_name_mapping(assets["adt_name_mapping"])
    targets = read_targets(args.target_proteins, mapping, proteins)
    protein_names = list(proteins)
    selected = [protein_names.index(name) for name in targets]
    LOGGER.info("Mode: %s. Target proteins: %s", args.mode, ", ".join(targets))

    observed = prepare_observed_adt(args.adt, targets, mapping, proteins, simulation)
    raw_rna = ad.read_h5ad(args.rna)
    if not raw_rna.obs_names.is_unique:
        raise ValueError("RNA cell IDs must be unique.")
    raw_vocabulary = json.loads(assets["gene_vocabulary"].read_text(encoding="utf-8"))
    rna = preprocess_rna(raw_rna, raw_vocabulary, **DEFAULT_PREPROCESSING)
    del raw_rna
    preprocessed = args.output_dir / "preprocessed"
    preprocessed.mkdir()
    rna_path = preprocessed / "rna.h5ad"
    observed_path = preprocessed / "observed_adt.h5ad"
    rna.write_h5ad(rna_path)
    observed.write_h5ad(observed_path)

    cells = rna.obs_names.intersection(observed.obs_names)
    if cells.empty:
        raise ValueError("RNA and observed ADT have no cells in common.")
    set_seed(config["inference"]["seed"])
    train_loader = prepare_training(rna_path, observed_path, config, training, genes, protein_names)
    config["inference"]["batch_size"] = training["batch_size"]
    values = torch.from_numpy(np.asarray(observed[cells, protein_names].X)).float()
    values[:, selected] = config["inference"]["adt_mask_value"]
    query_loader = make_prediction_loader(rna[cells], values, config, genes)
    del rna

    device = torch.device("cuda")
    pad_id = genes[config["rna"]["pad_token"]]
    model = load_model(args.checkpoint, config, assets, genes, proteins, device)
    LOGGER.info("Fine-tuning and predicting on %d paired cells", len(cells))
    fit_model(model, train_loader, query_loader, training, device, pad_id, protein_names)
    torch.save(model.state_dict(), args.output_dir / "finetuned_model.pt")
    predictions, embeddings = predict(
        model, query_loader, device, pad_id, len(protein_names),
        save_embeddings=True, protein_indices=selected,
    )
    save_predictions(args.output_dir, predictions, embeddings, cells.tolist(), targets)
    if simulation:
        truth = read_ground_truth(args.adt, cells, targets, mapping, proteins)
        save_evaluation(args.output_dir, predictions, truth, targets, targets)


if __name__ == "__main__":
    main()
