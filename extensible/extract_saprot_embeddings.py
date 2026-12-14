#!/usr/bin/env python3
"""Extract protein-level SaProt embeddings from a structure-aware FASTA."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch


def read_fasta(path):
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                records.append((line[1:].strip(), []))
            elif records:
                records[-1][1].append(line)
            else:
                raise ValueError("The FASTA must start with a header.")
    if not records or any(not header or not chunks for header, chunks in records):
        raise ValueError("Supply a nonempty FASTA with a header and sequence for every protein.")
    accessions = [header.split()[0].upper() for header, _ in records]
    if len(set(accessions)) != len(accessions):
        raise ValueError("FASTA headers must start with unique UniProt accessions.")
    return [(header, "".join(chunks)) for header, chunks in records]


def extract(args, records):
    sys.path.insert(0, str(args.saprot_code.resolve()))
    from model.saprot.base import SaprotBaseModel
    from transformers import EsmTokenizer

    model = SaprotBaseModel(task="base", config_path=str(args.saprot_checkpoint), load_pretrained=True)
    tokenizer = EsmTokenizer.from_pretrained(str(args.saprot_checkpoint))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(records), args.batch_size):
            batch = [sequence for _, sequence in records[start:start + args.batch_size]]
            inputs = tokenizer(batch, return_tensors="pt", padding=True).to(device)
            embeddings.extend(vector.cpu() for vector in model.get_hidden_states(inputs, reduction="mean"))

    vectors = torch.stack(embeddings)
    if vectors.shape != (len(records), 1280) or not torch.isfinite(vectors).all():
        raise ValueError("Expected one finite 1,280-dimensional vector per protein from SaProt_650M_AF2.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".saprot-", dir=args.output.parent) as staging:
        staged = Path(staging) / "embeddings.pt"
        torch.save({"headers": [header for header, _ in records], "embeddings": vectors}, staged)
        staged.replace(args.output)
    print(f"Wrote {len(records)} SaProt embeddings to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="Structure-aware FASTA with UniProt accessions at the start of headers")
    parser.add_argument("--saprot-code", type=Path, required=True, help="Local checkout of the official SaProt repository")
    parser.add_argument("--saprot-checkpoint", type=Path, required=True, help="Directory containing the SaProt_650M_AF2 model and tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CUDA when available")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not (args.saprot_code / "model/saprot/base.py").is_file():
        parser.error("--saprot-code must point to a SaProt source checkout.")
    if not args.saprot_checkpoint.is_dir():
        parser.error("--saprot-checkpoint must point to a local SaProt model directory.")
    if args.fasta.resolve() == args.output.resolve():
        parser.error("The input FASTA and output must be different files.")
    try:
        extract(args, read_fasta(args.fasta))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
