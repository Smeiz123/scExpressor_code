#!/usr/bin/env python3
"""Predict protein abundance from perturbed RNA using scExpressor."""

import argparse
import json
import logging
import sys
from pathlib import Path

import anndata as ad
import torch
from scgpt.utils import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from preprocess.preprocess_protein import preprocess_adt
from preprocess.process_gene import DEFAULT_PREPROCESSING, load_protected_genes, preprocess_rna
from scexpressor_model.pipeline import (
    DEFAULT_CONFIG, load_config, load_model, load_name_mapping,
    predict, prepare_data, save_evaluation, save_predictions,
)
from scexpressor_model.training import (
    DEFAULT_TRAINING_CONFIG, fit_model, load_training_config, prepare_training,
)


LOGGER = logging.getLogger(__name__)


def prepare_split(rna_path, adt_path, output_dir, gene_vocabulary, protein_vocabulary, mapping, protected_genes):
    """Preprocess RNA and any paired ADT, retaining the protected RNA features."""
    raw_rna = ad.read_h5ad(rna_path)
    if not raw_rna.obs_names.is_unique:
        raise ValueError(f"RNA cell IDs must be unique in {rna_path}.")
    rna = preprocess_rna(raw_rna, gene_vocabulary, protected_genes=protected_genes, **DEFAULT_PREPROCESSING)
    matched = rna.var_names.isin(protected_genes).sum()
    LOGGER.info("Retained %d protected genes in %s", matched, rna_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_rna = output_dir / "rna.h5ad"
    rna.write_h5ad(processed_rna)
    del raw_rna, rna

    processed_adt = None
    if adt_path is not None:
        raw_adt = ad.read_h5ad(adt_path)
        if not raw_adt.obs_names.is_unique:
            raise ValueError(f"ADT cell IDs must be unique in {adt_path}.")
        processed_adt = output_dir / "adt.h5ad"
        preprocess_adt(raw_adt, mapping, protein_vocabulary).write_h5ad(processed_adt)
    return processed_rna, processed_adt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("zero-shot", "finetune"), required=True,
        help="Predict directly from a checkpoint or fine-tune on control cells first",
    )
    parser.add_argument("--reference-rna", type=Path, help="Control RNA counts H5AD for fine-tuning")
    parser.add_argument("--reference-adt", type=Path, help="Control ADT counts H5AD for fine-tuning")
    parser.add_argument("--query-rna", type=Path, required=True, help="Perturbed RNA counts H5AD")
    parser.add_argument("--query-adt", type=Path, help="Measured perturbed ADT counts H5AD for evaluation")
    parser.add_argument("--protected-genes", type=Path, required=True, help="JSON list of protected genes")
    parser.add_argument("--checkpoint", type=Path, required=True, help="scExpressor checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--prediction-batch-size", type=int)
    parser.add_argument("--save-embeddings", action="store_true")
    args = parser.parse_args()

    finetune = args.mode == "finetune"
    if finetune and (args.reference_rna is None or args.reference_adt is None):
        parser.error("--mode finetune requires both --reference-rna and --reference-adt.")
    if not finetune and (args.reference_rna is not None or args.reference_adt is not None):
        parser.error("Reference inputs are used in --mode finetune.")
    if args.prediction_batch_size is not None and args.prediction_batch_size < 1:
        parser.error("--prediction-batch-size must be positive.")
    inputs = (
        args.query_rna, args.query_adt, args.reference_rna, args.reference_adt,
        args.protected_genes, args.checkpoint, args.model_config,
    )
    if finetune:
        inputs += (args.training_config,)
    for path in inputs:
        if path is not None and not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be a new or empty directory.")
    if not torch.cuda.is_available():
        parser.error("Perturbation prediction requires a CUDA GPU with FlashAttention support.")

    try:
        protected_genes = load_protected_genes(args.protected_genes)
    except ValueError as error:
        parser.error(str(error))
    if not protected_genes:
        parser.error("--protected-genes must list at least one gene.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "log.txt", mode="w")],
    )
    LOGGER.info("Mode: %s. Checkpoint: %s", args.mode, args.checkpoint)
    config, assets, vocabulary, protein_vocabulary = load_config(args.model_config)
    protein_names = list(protein_vocabulary)
    raw_vocabulary = json.loads(assets["gene_vocabulary"].read_text(encoding="utf-8"))
    mapping = load_name_mapping(assets["adt_name_mapping"])
    preprocessed = args.output_dir / "preprocessed"
    query_rna, query_adt = prepare_split(
        args.query_rna, args.query_adt, preprocessed / "query",
        raw_vocabulary, protein_vocabulary, mapping, protected_genes,
    )
    set_seed(config["inference"]["seed"])

    if finetune:
        reference_rna, reference_adt = prepare_split(
            args.reference_rna, args.reference_adt, preprocessed / "reference",
            raw_vocabulary, protein_vocabulary, mapping, protected_genes,
        )
        training = load_training_config(args.training_config)
        train_loader = prepare_training(
            reference_rna, reference_adt, config, training, vocabulary, protein_names,
            protected_genes=protected_genes,
        )
        config["inference"]["batch_size"] = training["batch_size"]
    if args.prediction_batch_size is not None:
        config["inference"]["batch_size"] = args.prediction_batch_size
    query_loader, truth, targets, cells = prepare_data(
        query_rna, query_adt, args.query_adt, config, vocabulary, protein_names, mapping,
        protected_genes=protected_genes,
    )

    device = torch.device("cuda")
    model = load_model(args.checkpoint, config, assets, vocabulary, protein_vocabulary, device)
    pad_id = vocabulary[config["rna"]["pad_token"]]
    if finetune:
        LOGGER.info("Fine-tuning on %d reference cells", len(train_loader.dataset))
        fit_model(model, train_loader, query_loader, training, device, pad_id, protein_names)
        torch.save(model.state_dict(), args.output_dir / "finetuned_model.pt")
        del train_loader

    LOGGER.info("Predicting %d query cells with batch size %d", len(cells), query_loader.batch_size)
    predictions, embeddings = predict(
        model, query_loader, device, pad_id, len(protein_names), save_embeddings=args.save_embeddings,
    )
    save_predictions(args.output_dir, predictions, embeddings, cells, protein_names)
    if truth is not None:
        save_evaluation(args.output_dir, predictions, truth, targets, protein_names)


if __name__ == "__main__":
    main()
