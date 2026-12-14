"""Run paired spatial fine-tuning or SaProt zero-shot on an expanded panel."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from scgpt.tokenizer import tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed
from torch.nn.parallel import DistributedDataParallel

from .data import (
    MAX_PROTEIN_SLOTS, attach_spatial_to_data_pt, load_and_preprocess_data,
    load_eval_target_proteins, prepare_data, prepare_data_eval, prepare_dataloader,
    tokenize_protein,
)
from .evaluation import performance, save_adt_prediction_adata
from .model import (
    BLIP_Pretrain, CombinedModel, TransformerModel, apply_saprot_alignment,
    expand_protein_name_to_idx, load_saprot_alignment, load_state_dict_flexible,
)
from .runtime import cleanup_distributed, init_distributed, read_json_file, read_pickle_file, setup_logging
from .training import fit_spatial


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets/base"
TONSIL = ROOT / "assets/tonsil"
EXAMPLE = ROOT / "example_data"
GENE_VOCABULARY = ROOT.parent / "preprocess" / "vocab.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="workflow", required=True)
    fine = commands.add_parser("spatial-finetune", help="Fine-tune on paired spatial RNA and ADT")
    zero = commands.add_parser("zero-shot", help="Predict masked proteins with SaProt and a frozen checkpoint")
    for command in (fine, zero):
        command.add_argument("--query-rna", type=Path)
        command.add_argument("--query-adt", type=Path)
        command.add_argument("--target-proteins", type=Path, help="One protein name per line or assignment TSV")
        command.add_argument("--checkpoint", type=Path, default=BASE / "SaProt_3.2M.pt")
        command.add_argument("--adt-vocabulary", type=Path, default=TONSIL / "adt_vocabulary.pickle")
        command.add_argument("--adt-name-mapping", type=Path, default=TONSIL / "adt_name_mapping.pickle")
        command.add_argument("--saprot-alignment", type=Path, help="SaProt tensor aligned to the requested vocabulary")
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--save-embeddings", action="store_true")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--batch-size", type=int, default=32)
    fine.add_argument("--reference-rna", type=Path)
    fine.add_argument("--reference-adt", type=Path)
    fine.add_argument("--new-protein-embedding", choices=("learned", "saprot"), required=True)
    fine.add_argument("--validation-fraction", type=float, default=0.05)
    fine.add_argument("--stage1-epochs", dest="stage1_max_epochs", type=int, default=10)
    fine.add_argument("--stage2-epochs", dest="stage2_max_epochs", type=int, default=5)
    args = parser.parse_args()
    fine_tune = args.workflow == "spatial-finetune"
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU with FlashAttention support is required.")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        parser.error("Use one GPU per run.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if (args.query_rna is None) != (args.query_adt is None):
        parser.error("Supply query RNA and ADT together.")
    query = EXAMPLE / ("Tonsil" if fine_tune else "TonsilAddOns")
    args.query_rna = args.query_rna or query / "rna.h5ad"
    args.query_adt = args.query_adt or query / "adt.h5ad"
    args.target_proteins = args.target_proteins or TONSIL / ("shared_panel.tsv" if fine_tune else "zero_shot_targets.tsv")
    if fine_tune:
        if (args.reference_rna is None) != (args.reference_adt is None):
            parser.error("Supply reference RNA and ADT together.")
        args.reference_rna = args.reference_rna or EXAMPLE / "TonsilAddOns/rna.h5ad"
        args.reference_adt = args.reference_adt or EXAMPLE / "TonsilAddOns/adt.h5ad"
        if not 0 < args.validation_fraction < 1 or min(args.stage1_max_epochs, args.stage2_max_epochs) < 1:
            parser.error("Use a validation fraction between 0 and 1 and positive stage lengths.")
        args.stage1_no_early_stop_epochs = min(5, args.stage1_max_epochs)
        args.stage2_no_early_stop_epochs = min(3, args.stage2_max_epochs)
        args.epochs = args.stage1_max_epochs + args.stage2_max_epochs
        args.lr = 1e-5
        args.lr_spatial = 5e-5
        args.early_stop_patience = 2
        args.warmup_steps = 500
    else:
        args.new_protein_embedding = "saprot"
    if args.new_protein_embedding == "learned" and args.saprot_alignment is not None:
        parser.error("--saprot-alignment applies to --new-protein-embedding saprot.")
    default_alignment = BASE if args.new_protein_embedding == "learned" else TONSIL
    args.saprot_alignment = args.saprot_alignment or default_alignment / "saprot_alignment.pt"
    input_files = [
        args.query_rna, args.query_adt, args.checkpoint, args.target_proteins,
        args.adt_vocabulary, args.adt_name_mapping, args.saprot_alignment,
    ]
    if fine_tune:
        input_files.extend((args.reference_rna, args.reference_adt))
    for path in input_files:
        if not path.is_file():
            parser.error(f"Missing input file {path}")
    args.use_spatial_gcn = fine_tune
    args.spatial_k = 6
    args.spatial_gcn_layers = 1
    args.spatial_hops = 1
    args.save_dir = args.output_dir
    return args


def make_gene_tokens(counts, genes, vocabulary):
    return tokenize_and_pad_batch(
        counts, np.array(vocabulary(genes), dtype=int), max_len=3001,
        vocab=vocabulary, pad_token="<pad>", pad_value=-2, append_cls=True,
        include_zero_gene=False,
    )


def prepare_loader(pair, vocabulary, targets, protein_vocabulary, args, logger, name, *, training=False, distributed=False):
    _, adt, counts, genes, coords = pair
    gene_tokens = make_gene_tokens(counts, genes, vocabulary)
    protein_tokens = tokenize_protein(adt)
    if training:
        tensors = prepare_data(gene_tokens, protein_tokens, "human", 0.01, 0.99)
    else:
        tensors, targets = prepare_data_eval(gene_tokens, protein_tokens, targets, "human", protein_vocabulary)
    tensors, knn = attach_spatial_to_data_pt(tensors, coords, spatial_k=args.spatial_k, logger=logger, split_name=name)
    loader = prepare_dataloader(tensors, args.batch_size, shuffle=training, distributed=distributed)
    return loader, tensors, knn, targets


def split_reference(pair, args):
    rna, adt, counts, genes, coords = pair
    n_validation = max(2, int(round(rna.n_obs * args.validation_fraction)))
    if n_validation >= rna.n_obs:
        raise ValueError("The reference needs more spots than the validation split.")
    rng = np.random.RandomState(args.seed)
    validation = np.sort(rng.choice(rna.n_obs, size=n_validation, replace=False))
    training_mask = np.ones(rna.n_obs, dtype=bool)
    training_mask[validation] = False
    training = np.flatnonzero(training_mask)

    def subset(indices):
        return rna[indices, :].copy(), adt[indices, :].copy(), counts[indices], genes, coords[indices]

    return subset(training), subset(validation)


def make_model(args, vocabulary, proteins, device, logger, rank):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {name.removeprefix("module."): value for name, value in checkpoint.items()}
    vectors, present, dim = load_saprot_alignment(args.saprot_alignment, MAX_PROTEIN_SLOTS, logger, rank)
    if vectors is None:
        raise ValueError("A readable SaProt alignment is required.")
    fixed_vocabulary = read_pickle_file(BASE / "adt_vocabulary.pickle")
    if any(proteins.get(name) != slot for name, slot in fixed_vocabulary.items()):
        raise ValueError("The expanded vocabulary must preserve the slots in the pretrained vocabulary.")
    new_proteins = {name: slot for name, slot in proteins.items() if name not in fixed_vocabulary}
    new_slots = list(new_proteins.values())
    if len(set(proteins.values())) != len(proteins) or any(slot < 0 or slot >= MAX_PROTEIN_SLOTS for slot in proteins.values()):
        raise ValueError("Each protein needs a distinct slot within the checkpoint's capacity.")
    if new_slots:
        expected = args.new_protein_embedding == "saprot"
        if not (present[new_slots] == expected).all():
            raise ValueError(f"The alignment does not match the requested {args.new_protein_embedding} representation.")
    logger.info("Additional proteins and slots %s", new_proteins)
    logger.info("SaProt active for %d of %d additional proteins", int(present[new_slots].sum()), len(new_slots))

    rna = TransformerModel(
        len(vocabulary), 512, 8, 512, 12, 3, n_cls=1,
        vocab=vocabulary, dropout=0.2, pad_token="<pad>", pad_value=-2,
        n_input_bins=51, use_fast_transformer=True, fast_transformer_backend="flash",
        human_embedding_weight=state["rna_model.human_species_embedding.emb.weight"],
        mouse_embedding_weight=state["rna_model.mouse_species_embedding.emb.weight"],
    )
    adt = BLIP_Pretrain(
        num_tokens2=MAX_PROTEIN_SLOTS, adt_max_seq_len=MAX_PROTEIN_SLOTS,
        depth=6, use_gnn=True, protein_name_to_idx=expand_protein_name_to_idx(proteins, MAX_PROTEIN_SLOTS),
        ppi_edges_file=BASE / "gnn_edges.txt", saprot_full=vectors, has_saprot=present,
        saprot_dim=dim, use_spatial_gcn=args.use_spatial_gcn, spatial_gcn_layers=args.spatial_gcn_layers,
    )
    model = CombinedModel(rna, adt)
    load_state_dict_flexible(model, state, logger, rank)
    model.to(device)
    apply_saprot_alignment(model, vectors, present, logger, rank)
    return model


def save_run(args, result, selection, query_rna, query_adt, proteins, logger):
    predicted, truth, rmse, pearson, mean_pearson, global_rmse, embeddings, spatial = result
    output = args.output_dir
    torch.save(predicted, output / "best_predicted_adt_data.pt")
    torch.save(truth, output / "best_true_adt_data.pt")
    if embeddings is not None:
        torch.save(embeddings, output / "best_cross_embeddings.pt")
    save_adt_prediction_adata(
        predicted, truth, query_rna.obs_names, proteins, output / "best_predicted_protein.h5ad",
        logger=logger, template_adata=query_rna,
    )
    summaries = {
        "best_pearson_scores.json": pearson,
        "best_rmse_scores.json": rmse,
        "best_spatial_metrics.json": spatial,
        "best_metrics.json": {
            **selection, "test_mean_pearson": float(mean_pearson), "test_global_avg_rmse": float(global_rmse),
        },
    }
    for filename, values in summaries.items():
        (output / filename).write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    query_rna.write_h5ad(output / "processed_rna_test.h5ad")
    query_adt.write_h5ad(output / "processed_adt_test.h5ad")


def run(args):
    distributed, rank, _, local_rank = init_distributed("LOCAL_RANK" in os.environ)
    device = torch.device("cuda", local_rank)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(args.output_dir / "log.txt", rank)
    logger.info("Running %s with %s representations", args.workflow, args.new_protein_embedding)
    logger.info("Arguments %s", vars(args))
    logger.info("PyTorch %s, CUDA %s, GPU %s", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(device))
    config = {
        "n_bins": 51, "amp": True, "batch_size": args.batch_size,
        "CLS": False, "CCE": False, "MVC": False, "ECS": False,
    }
    set_seed(args.seed)
    genes = read_json_file(GENE_VOCABULARY)
    species_mapping = read_pickle_file(BASE / "human_mouse_align.pickle")
    proteins = read_pickle_file(args.adt_vocabulary)
    protein_mapping = read_pickle_file(args.adt_name_mapping)
    targets = load_eval_target_proteins(args.target_proteins, logger, rank)
    if not targets or any(name not in proteins for name in targets):
        raise ValueError("All target proteins must be listed in the expanded vocabulary.")
    if args.workflow == "zero-shot":
        fixed_vocabulary = read_pickle_file(BASE / "adt_vocabulary.pickle")
        if any(name in fixed_vocabulary for name in targets):
            raise ValueError("This zero-shot workflow expects targets outside the fixed vocabulary.")

    def load_pair(rna_path, adt_path):
        pair = load_and_preprocess_data(
            rna_path, adt_path, "human", species_mapping, genes, protein_mapping, proteins, config, logger,
        )
        if args.use_spatial_gcn and pair[-1] is None:
            raise ValueError(f"Spatial fine-tuning requires spatial coordinates for {rna_path}.")
        return pair

    if args.use_spatial_gcn:
        reference = load_pair(args.reference_rna, args.reference_adt)
        train_data, valid_data = split_reference(reference, args)
        del reference
        logger.info("Reference split has %d training spots and %d validation spots", train_data[0].n_obs, valid_data[0].n_obs)
    query = load_pair(args.query_rna, args.query_adt)
    query_measured = set(query[1].uns.get("matched_proteins", query[1].var_names))
    missing_measurements = [name for name in targets if name not in query_measured]
    if missing_measurements:
        raise ValueError(f"Query ADT has no measurements for {', '.join(missing_measurements)}.")
    logger.info(
        "Query panel has %d measured targets and %d measured context proteins",
        len(targets), len(query_measured - set(targets)),
    )
    vocabulary = GeneVocab.from_file(GENE_VOCABULARY)
    for special in ("<pad>", "<cls>", "<eoc>"):
        if special not in vocabulary:
            vocabulary.append_token(special)
    if args.use_spatial_gcn:
        measured = set(valid_data[1].uns.get("matched_proteins", valid_data[1].var_names))
        validation_targets = [name for name in targets if name in measured]
        if not validation_targets:
            raise ValueError("Reference ADT has no measurements for the requested targets.")
        reference_name = args.reference_rna.parent.name
        train_loader, train_pt, train_knn, _ = prepare_loader(
            train_data, vocabulary, targets, proteins, args, logger, "reference training",
            training=True, distributed=distributed,
        )
        valid_loader, valid_pt, valid_knn, valid_targets = prepare_loader(
            valid_data, vocabulary, validation_targets, proteins, args, logger, "reference validation",
        )
        training = [{"name": reference_name, "loader": train_loader, "pt": train_pt, "knn_idx": train_knn}]
        validation = [{
            "name": reference_name, "loader": valid_loader, "pt": valid_pt, "knn_idx": valid_knn,
            "template_adata": valid_data[0], "obs_names": valid_data[0].obs_names, "protein_names": valid_targets,
        }]
        del train_data, valid_data
    query_loader, query_pt, query_knn, query_targets = prepare_loader(
        query, vocabulary, targets, proteins, args, logger, "query",
        distributed=distributed and not args.use_spatial_gcn,
    )
    query_rna, query_adt = query[:2]
    del query
    model = make_model(args, vocabulary, proteins, device, logger, rank)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    try:
        if args.use_spatial_gcn:
            result, selection = fit_spatial(
                args, model, training, validation, query_loader, query_pt, query_knn, query_rna,
                query_targets, proteins, vocabulary, config, device, distributed, logger, rank,
            )
        else:
            result = performance(
                model, query_loader, device, vocabulary, "<pad>", query_targets, proteins, args.output_dir,
                logger, rank, use_spatial_gcn=False, full_data_pt=query_pt, knn_idx=query_knn,
                collect_embeddings=args.save_embeddings,
            )
            selection = {"selected_epoch": 0}
        if rank == 0:
            save_run(args, result, selection, query_rna, query_adt, proteins, logger)
            logger.info("Saved completed run to %s", args.output_dir)
    finally:
        if dist.is_initialized():
            cleanup_distributed()


def main():
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            cleanup_distributed()
