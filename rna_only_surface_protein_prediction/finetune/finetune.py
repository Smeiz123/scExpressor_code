#!/usr/bin/env python3
"""Fine-tune scExpressor on paired reference data and predict proteins for a query."""

import argparse
import logging
import sys
from pathlib import Path

import torch
from scgpt.utils import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scexpressor_model.pipeline import (
    DEFAULT_CONFIG, load_config, load_model, load_name_mapping, predict,
    prepare_data, save_evaluation, save_predictions,
)
from scexpressor_model.training import (
    DEFAULT_TRAINING_CONFIG, fit_model, load_training_config, prepare_training,
)


LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference-rna", "reference-adt", "query-rna", "checkpoint", "output-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--query-adt", type=Path, help="Preprocessed query ADT ground truth")
    parser.add_argument("--target-adt-file", type=Path, help="Original query ADT H5AD")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    args = parser.parse_args()
    if bool(args.query_adt) != bool(args.target_adt_file):
        parser.error("--query-adt and --target-adt-file must be supplied together.")
    if not torch.cuda.is_available():
        parser.error("Fine-tuning requires a CUDA GPU with FlashAttention support.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "log.txt", mode="w")],
    )
    config, assets, vocabulary, protein_vocabulary = load_config(args.model_config)
    training = load_training_config(args.training_config)
    set_seed(config["inference"]["seed"])
    protein_names = list(protein_vocabulary)
    train_loader = prepare_training(
        args.reference_rna, args.reference_adt, config, training, vocabulary, protein_names,
    )
    config["inference"]["batch_size"] = training["batch_size"]
    mapping = load_name_mapping(assets["adt_name_mapping"]) if args.query_adt else {}
    query_loader, truth, targets, cells = prepare_data(
        args.query_rna, args.query_adt, args.target_adt_file, config, vocabulary, protein_names, mapping,
    )
    device = torch.device("cuda")
    pad_id = vocabulary[config["rna"]["pad_token"]]
    model = load_model(args.checkpoint, config, assets, vocabulary, protein_vocabulary, device)
    LOGGER.info("Fine-tuning on %d cells, then predicting %d query cells", len(train_loader.dataset), len(cells))
    fit_model(model, train_loader, query_loader, training, device, pad_id, protein_names)
    torch.save(model.state_dict(), args.output_dir / "finetuned_model.pt")
    predictions, embeddings = predict(
        model, query_loader, device, pad_id, len(protein_names), save_embeddings=truth is not None,
    )
    save_predictions(args.output_dir, predictions, embeddings, cells, protein_names)
    if truth is not None:
        save_evaluation(args.output_dir, predictions, truth, targets, protein_names)


if __name__ == "__main__":
    main()
