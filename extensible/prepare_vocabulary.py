#!/usr/bin/env python3
"""Assign additional proteins to reserved scExpressor vocabulary slots."""

import argparse
import csv
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scexpressor_extensible.runtime import read_pickle_file


BASE_ASSETS = Path(__file__).resolve().parent / "assets/base"


def read_protein_table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"protein_name", "uniprot_id"}.issubset(reader.fieldnames or []):
            raise ValueError("The TSV must have protein_name and uniprot_id columns.")
        proteins = [
            {
                "protein_name": (row["protein_name"] or "").strip(),
                "uniprot_id": (row["uniprot_id"] or "").strip().upper(),
                "aliases": [alias.strip() for alias in (row.get("aliases") or "").split("|") if alias.strip()],
            }
            for row in reader
        ]
    names = [protein["protein_name"] for protein in proteins]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Supply at least one protein and give each row a unique, nonempty protein_name.")
    return proteins


def read_saprot_embeddings(path, embedding_dim):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    headers, vectors = payload["headers"], payload["embeddings"]
    if vectors.shape != (len(headers), embedding_dim):
        raise ValueError(f"Expected one {embedding_dim}-dimensional embedding per FASTA header.")
    if not torch.isfinite(vectors).all():
        raise ValueError("SaProt embeddings contain non-finite values.")

    by_accession = {}
    for header, vector in zip(headers, vectors):
        fields = header.split()
        if not fields:
            raise ValueError("Each FASTA header must start with a UniProt accession.")
        accession = fields[0].upper()
        if accession in by_accession:
            raise ValueError(f"Multiple SaProt embeddings found for {accession}.")
        by_accession[accession] = vector
    return by_accession


def prepare_vocabulary(protein_table, embedding_path, output_dir):
    proteins = read_protein_table(protein_table)
    vocabulary = read_pickle_file(BASE_ASSETS / "adt_vocabulary.pickle")
    name_mapping = read_pickle_file(BASE_ASSETS / "adt_name_mapping.pickle")
    base_alignment = torch.load(BASE_ASSETS / "saprot_alignment.pt", map_location="cpu", weights_only=True)
    vectors = base_alignment["saprot_full"]
    has_saprot = base_alignment["has_saprot"]
    capacity, embedding_dim = vectors.shape

    candidate_slots = range(len(vocabulary), len(vocabulary) + len(proteins))
    if candidate_slots.stop > capacity:
        raise ValueError(f"The base checkpoint has {capacity - len(vocabulary)} free protein slots.")
    for protein, slot in zip(proteins, candidate_slots):
        name = protein["protein_name"]
        if name in vocabulary or name_mapping.get(name) in vocabulary:
            raise ValueError(f"{name!r} already resolves to a protein in the vocabulary.")
        vocabulary[name] = slot

    embeddings = read_saprot_embeddings(embedding_path, embedding_dim) if embedding_path else {}
    assignments = []
    for protein in proteins:
        name, accession = protein["protein_name"], protein["uniprot_id"]
        slot = vocabulary[name]
        for alias in (name, *protein["aliases"]):
            current = alias if alias in vocabulary else name_mapping.get(alias)
            if current in vocabulary and current != name:
                raise ValueError(f"ADT name {alias!r} already maps to {current!r}.")
            name_mapping[alias] = name

        if embedding_path is not None:
            if accession not in embeddings:
                raise ValueError(f"Missing SaProt embedding for {name!r} ({accession or 'no UniProt ID'}).")
            vectors[slot] = embeddings[accession]
            has_saprot[slot] = True

        assignments.append({"protein_name": name, "uniprot_id": accession, "vocab_id": slot})

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    with TemporaryDirectory(prefix=".vocabulary-", dir=output_dir.parent) as staging:
        staged = Path(staging) / "assets"
        staged.mkdir()
        for filename, value in (("adt_vocabulary.pickle", vocabulary), ("adt_name_mapping.pickle", name_mapping)):
            with (staged / filename).open("wb") as handle:
                pickle.dump(value, handle)
        with (staged / "new_protein_assignment.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(assignments[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(assignments)
        if embedding_path is not None:
            alignment = base_alignment | {
                "expanded_vocab_size": len(vocabulary),
                "new_protein_names": [row["protein_name"] for row in assignments],
            }
            torch.save(alignment, staged / "saprot_alignment.pt")
        staged.rename(output_dir)
    print(f"Wrote vocabulary assets for {len(assignments)} added proteins to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein-table", type=Path, required=True, help="TSV with protein_name, uniprot_id, and optional aliases")
    parser.add_argument("--new-protein-embedding", choices=("saprot", "learned"), default="saprot")
    parser.add_argument("--saprot-embeddings", type=Path, help="Protein-level SaProt embeddings from extract_saprot_embeddings.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for expanded vocabulary assets")
    args = parser.parse_args()
    if (args.new_protein_embedding == "saprot") != (args.saprot_embeddings is not None):
        parser.error("--saprot-embeddings is required for saprot mode and omitted for learned mode.")
    try:
        prepare_vocabulary(args.protein_table, args.saprot_embeddings, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
