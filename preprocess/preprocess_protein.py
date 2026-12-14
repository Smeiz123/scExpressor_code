#!/usr/bin/env python3
"""Preprocess one human ADT dataset for scExpressor."""

import argparse
import logging
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse


LOGGER = logging.getLogger(__name__)
ASSET_DIR = Path(__file__).resolve().parent
IMPUTATION_MASK = "imputation_mask"
SIMULATION_DEFAULTS = {
    "missing_cell_ratio": 0.3,
    "missing_protein_ratio": 0.4,
    "missing_low_quantile": 0.3,
    "min_masked_entries": 11,
    "missing_seed": 42,
}


def load_dictionary(path):
    """Read a trusted model dictionary."""
    with path.open("rb") as handle:
        return pickle.load(handle)


def select_adt_counts(adata):
    """Use the first available raw count layer."""
    for layer in ("raw", "counts"):
        if layer in adata.layers:
            LOGGER.info("Using the %s layer as counts", layer)
            return adata.layers[layer]
    return adata.X


def normalize_adt(adata):
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.scale(adata)


def match_adt_features(adata, name_mapping, vocabulary):
    aligned_names = adata.var.rename(index=name_mapping).index
    keep_first = ~aligned_names.duplicated(keep="first")
    matched = keep_first & aligned_names.isin(vocabulary)
    if not matched.any():
        raise ValueError("No aligned ADT names match the protein vocabulary.")

    protein_names = pd.Index(list(vocabulary))
    target_columns = protein_names.get_indexer(aligned_names[matched])
    return matched, protein_names, target_columns


def project_adt(adata, values, name_mapping, vocabulary):
    matched, protein_names, target_columns = match_adt_features(adata, name_mapping, vocabulary)
    measured = values[:, matched]
    if issparse(measured):
        measured = measured.toarray()

    expression = np.zeros((adata.n_obs, len(protein_names)), dtype=np.float32)
    expression[:, target_columns] = measured
    LOGGER.info("Matched %d of %d vocabulary proteins", matched.sum(), len(protein_names))
    projected = ad.AnnData(expression, obs=adata.obs.copy(), var=pd.DataFrame(index=protein_names))
    return projected, target_columns


def preprocess_adt(adata, name_mapping, vocabulary):
    """Normalize the original panel and project it onto the model vocabulary."""
    counts = select_adt_counts(adata)
    if counts is not adata.X:
        adata.X = counts.copy()
    normalize_adt(adata)
    projected, _ = project_adt(adata, adata.X, name_mapping, vocabulary)
    return projected


def simulate_missingness(values, cell_ratio, protein_ratio, quantile, min_entries, seed):
    """Select low nonzero raw counts within a random subset of cells."""
    if not (0 < cell_ratio <= 1 and 0 < protein_ratio <= 1 and 0 <= quantile <= 1):
        raise ValueError("Cell and protein ratios must be in (0, 1] and quantile in [0, 1].")
    if min_entries < 1:
        raise ValueError("Minimum masked entries per protein must be at least one.")

    rng = np.random.default_rng(seed)
    mask = np.zeros(values.shape, dtype=bool)
    for cell in np.flatnonzero(rng.random(values.shape[0]) < cell_ratio):
        valid = np.flatnonzero(values[cell] > 0)
        if not valid.size:
            continue
        threshold = np.quantile(values[cell, valid], quantile)
        candidates = valid[values[cell, valid] <= threshold]
        count = max(1, round(candidates.size * protein_ratio))
        mask[cell, rng.choice(candidates, size=count, replace=False)] = True
    mask[:, mask.sum(axis=0) < min_entries] = False
    return mask


def add_missingness_arguments(parser):
    simulation = parser.add_argument_group("Simulation settings")
    for name, default in SIMULATION_DEFAULTS.items():
        simulation.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)


def get_simulation_settings(args):
    return {name: getattr(args, name) for name in SIMULATION_DEFAULTS}


def preprocess_adt_for_imputation(adata, name_mapping, vocabulary, *, mode, simulation_settings=None):
    """Prepare a vocabulary-aligned ADT input, its mask, and simulation labels."""
    counts = select_adt_counts(adata)
    raw, measured_columns = project_adt(adata, counts, name_mapping, vocabulary)
    if not np.isfinite(raw.X).all() or (raw.X < 0).any():
        raise ValueError("Missing imputation requires finite, nonnegative raw ADT counts.")

    truth = None
    if mode == "simulation":
        settings = SIMULATION_DEFAULTS | (simulation_settings or {})
        mask = simulate_missingness(
            raw.X, settings["missing_cell_ratio"], settings["missing_protein_ratio"],
            settings["missing_low_quantile"], settings["min_masked_entries"], settings["missing_seed"],
        )
        truth = raw.copy()
        normalize_adt(truth)
    elif mode == "recovery":
        mask = np.zeros(raw.shape, dtype=bool)
        mask[:, measured_columns] = raw.X[:, measured_columns] == 0
    else:
        raise ValueError(f"Unknown missing imputation mode: {mode}")

    raw.X[mask] = 0
    normalize_adt(raw)
    # Scaling can change zeros. Keep missing entries at the training padding value.
    raw.X[mask] = 0
    raw.layers[IMPUTATION_MASK] = mask
    LOGGER.info("Identified %d entries to impute across %d proteins", mask.sum(), mask.any(axis=0).sum())
    return raw, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", required=True, type=Path, help="Input ADT .h5ad file")
    parser.add_argument("--output_file", required=True, type=Path, help="Output ADT .h5ad file")
    parser.add_argument("--mode", choices=("standard", "simulation", "recovery"), default="standard")
    parser.add_argument("--ground-truth-file", type=Path, help="Complete preprocessed ADT output in simulation mode")
    parser.add_argument(
        "--adt_name_mapping", type=Path, default=ASSET_DIR / "adt_name_mapping.pickle",
        help="Trusted ADT name mapping pickle (defaults to the bundled file)",
    )
    parser.add_argument(
        "--adt_vocabulary", type=Path, default=ASSET_DIR / "adt_vocabulary.pickle",
        help="Trusted ADT vocabulary pickle (defaults to the bundled file)",
    )
    add_missingness_arguments(parser)
    args = parser.parse_args()

    if not args.input_file.is_file():
        parser.error(f"Input file does not exist: {args.input_file}")
    if args.mode == "simulation" and args.ground_truth_file is None:
        parser.error("--ground-truth-file is required in simulation mode.")
    if args.mode != "simulation" and args.ground_truth_file is not None:
        parser.error("--ground-truth-file is only accepted in simulation mode.")
    paths = [path for path in (args.input_file, args.output_file, args.ground_truth_file) if path is not None]
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                parser.error("Input and output paths must refer to different files.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    name_mapping = load_dictionary(args.adt_name_mapping)
    vocabulary = load_dictionary(args.adt_vocabulary)

    LOGGER.info("Reading %s", args.input_file)
    raw = ad.read_h5ad(args.input_file)
    if args.mode == "standard":
        result = preprocess_adt(raw, name_mapping, vocabulary)
    else:
        result, truth = preprocess_adt_for_imputation(
            raw, name_mapping, vocabulary, mode=args.mode, simulation_settings=get_simulation_settings(args),
        )
        if truth is not None:
            args.ground_truth_file.parent.mkdir(parents=True, exist_ok=True)
            truth.write_h5ad(args.ground_truth_file)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output_file)
    LOGGER.info("Saved %d cells and %d proteins to %s", *result.shape, args.output_file)


if __name__ == "__main__":
    main()
