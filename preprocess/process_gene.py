#!/usr/bin/env python3
"""Preprocess one human RNA expression dataset for zero-shot or perturbation analysis."""

import argparse
import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
from scipy.sparse import issparse


LOGGER = logging.getLogger(__name__)
DEFAULT_PREPROCESSING = {
    "filter_gene_by_counts": 20,
    "filter_cell_by_counts": 200,
    "normalize_total": 10000,
    "log1p": True,
    "binning": 51,
    "subset_hvg": 0,
}


def bin_expression(adata, layer, n_bins):
    """Assign nonzero values to per-cell quantile bins and reserve zero for zeros."""
    expression = adata.X if layer is None else adata.layers[layer]
    if issparse(expression):
        expression = expression.tocsr()
    binned = np.zeros(adata.shape, dtype=np.int64)
    edges = np.zeros((adata.n_obs, n_bins), dtype=np.float64)
    quantiles = np.linspace(0, 1, n_bins - 1)

    for index in range(adata.n_obs):
        row = expression[index]
        if issparse(row):
            row = row.toarray().ravel()
        if row.max() == 0:
            continue
        nonzero = np.flatnonzero(row)
        values = row[nonzero]
        edges[index, 1:] = np.quantile(values, quantiles)
        binned[index, nonzero] = np.digitize(values, edges[index], right=True)

    adata.layers["X_binned"] = binned
    adata.obsm["bin_edges"] = edges


def preprocess_rna(
    adata, vocabulary, *, filter_gene_by_counts, filter_cell_by_counts,
    normalize_total, log1p, binning, subset_hvg, protected_genes=None
):
    """Filter human genes and prepare expression layers for scExpressor."""
    for layer in ("raw", "counts"):
        if layer in adata.layers:
            LOGGER.info("Using the %s layer as counts", layer)
            adata.X = adata.layers[layer].copy()
            break

    adata = adata[:, ~adata.var_names.duplicated(keep="first")].copy()
    adata.var["gene_name"] = adata.var_names.tolist()
    in_vocab = adata.var_names.isin(vocabulary)
    adata.var["id_in_vocab"] = np.where(in_vocab, 1, -1)
    if not in_vocab.any():
        raise ValueError("No input gene names match the vocabulary.")
    adata = adata[:, in_vocab].copy()

    if protected_genes is not None and filter_gene_by_counts > 0:
        gene_counts = np.asarray(adata.X.sum(axis=0)).ravel()
        protected_mask = adata.var_names.isin(protected_genes)
        keep = (gene_counts >= filter_gene_by_counts) | protected_mask
        LOGGER.info(
            "Gene count filter kept %d of %d genes (%d protected genes matched)",
            keep.sum(), adata.n_vars, protected_mask.sum(),
        )
        adata = adata[:, keep].copy()

    if "X_binned" in adata.layers:
        LOGGER.info("Found X_binned. Reusing the existing preprocessing layers.")
        return adata

    if protected_genes is None and filter_gene_by_counts > 0:
        sc.pp.filter_genes(adata, min_counts=filter_gene_by_counts)
    if filter_cell_by_counts > 0:
        sc.pp.filter_cells(adata, min_counts=filter_cell_by_counts)
    if not adata.n_obs or not adata.n_vars:
        raise ValueError("No cells or genes remain after filtering.")

    if protected_genes is not None and issparse(adata.X):
        # Use stable sparse index order for normalization and serialization.
        adata.X.sort_indices()

    layer = None
    if normalize_total:
        adata.layers["X_normed"] = sc.pp.normalize_total(
            adata, target_sum=float(normalize_total), inplace=False
        )["X"]
        layer = "X_normed"

    if log1p:
        # Match the legacy layer assignment and Scanpy call.
        adata.layers["X_log1p"] = adata.X if layer is None else adata.layers[layer]
        sc.pp.log1p(adata, layer="X_log1p")
        layer = "X_log1p"

    if subset_hvg > 0:
        sc.pp.highly_variable_genes(
            adata, n_top_genes=subset_hvg, flavor="seurat_v3", subset=True
        )

    if binning is not None:
        if type(binning) is not int or binning < 2:
            raise ValueError("binning must be an integer of at least 2 or null.")
        LOGGER.info("Binning %d cells into %d bins", adata.n_obs, binning)
        bin_expression(adata, layer, binning)

    return adata


def load_protected_genes(path):
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, (list, dict)) or not all(isinstance(name, str) for name in names):
        raise ValueError("The protected genes file must contain a JSON list of names or an object keyed by name.")
    return set(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", required=True, type=Path, help="Input .h5ad file")
    parser.add_argument("--output_file", required=True, type=Path, help="Output .h5ad file")
    parser.add_argument("--vocab_file", required=True, type=Path, help="Human gene vocabulary JSON")
    parser.add_argument("--config", type=Path, help="JSON overrides for RNA preprocessing defaults")
    parser.add_argument(
        "--protected_genes_file", type=Path,
        help="JSON list of gene names or object keyed by gene name for perturbation preprocessing",
    )
    args = parser.parse_args()

    if not args.input_file.is_file():
        parser.error(f"Input file does not exist: {args.input_file}")
    if args.input_file.resolve() == args.output_file.resolve() or (
        args.output_file.exists() and args.input_file.samefile(args.output_file)
    ):
        parser.error("Input and output must be different files.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = DEFAULT_PREPROCESSING.copy()
    if args.config is not None:
        with args.config.open(encoding="utf-8") as config_file:
            overrides = json.load(config_file)
        if not isinstance(overrides, dict) or overrides.keys() - config.keys():
            parser.error("--config must be a JSON object containing only supported preprocessing keys.")
        config.update(overrides)
    with args.vocab_file.open(encoding="utf-8") as vocab_file:
        vocabulary = json.load(vocab_file)

    protected_genes = None
    if args.protected_genes_file is not None:
        try:
            protected_genes = load_protected_genes(args.protected_genes_file)
        except ValueError as error:
            parser.error(str(error))
        LOGGER.info("Loaded %d protected genes", len(protected_genes))

    LOGGER.info("Reading %s", args.input_file)
    result = preprocess_rna(
        ad.read_h5ad(args.input_file), vocabulary, protected_genes=protected_genes, **config
    )
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output_file)
    LOGGER.info("Saved %d cells and %d genes to %s", *result.shape, args.output_file)


if __name__ == "__main__":
    main()
