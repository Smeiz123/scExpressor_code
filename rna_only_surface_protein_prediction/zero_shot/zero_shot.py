#!/usr/bin/env python3
"""Predict human protein abundance without fine-tuning."""

import argparse
import logging
import sys
from pathlib import Path

import torch
from scgpt.utils import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scexpressor_model.pipeline import (
    DEFAULT_CONFIG, load_config, load_model, load_name_mapping,
    predict, prepare_data, save_evaluation, save_predictions,
)


LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rna-file", type=Path, required=True, help="Preprocessed RNA H5AD")
    parser.add_argument("--adt-file", type=Path, help="Preprocessed ADT ground truth H5AD")
    parser.add_argument("--target-adt-file", type=Path, help="Original ADT H5AD with measured protein names")
    parser.add_argument("--checkpoint", type=Path, required=True, help="scExpressor checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--save-embeddings", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if bool(args.adt_file) != bool(args.target_adt_file):
        parser.error("--adt-file and --target-adt-file must be supplied together.")
    if not torch.cuda.is_available():
        parser.error("This checkpoint requires a CUDA GPU with FlashAttention support.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "log.txt", mode="w")],
    )
    config, assets, vocabulary, protein_vocabulary = load_config(args.config)
    device = torch.device("cuda")
    set_seed(config["inference"]["seed"])
    protein_names = list(protein_vocabulary)
    name_mapping = load_name_mapping(assets["adt_name_mapping"]) if args.adt_file else {}
    loader, truth, targets, cells = prepare_data(
        args.rna_file, args.adt_file, args.target_adt_file, config,
        vocabulary, protein_names, name_mapping,
    )
    LOGGER.info("Predicting %d cells across %d proteins", len(cells), len(protein_names))
    model = load_model(args.checkpoint, config, assets, vocabulary, protein_vocabulary, device)
    save_embeddings = args.save_embeddings if args.save_embeddings is not None else truth is not None
    predictions, embeddings = predict(
        model, loader, device, vocabulary[config["rna"]["pad_token"]], len(protein_names), save_embeddings,
    )
    save_predictions(args.output_dir, predictions, embeddings, cells, protein_names)
    if truth is not None:
        save_evaluation(args.output_dir, predictions, truth, targets, protein_names)


if __name__ == "__main__":
    main()
