# Perturbation-response protein prediction

Transcriptome-only perturbation screens are more widely available than paired RNA–protein perturbation datasets such as Perturb-CITE-seq. scExpressor predicts surface-protein abundances from perturbed RNA using a model fine-tuned on paired RNA and ADT from Non-Targeting control cells. Protected genes stay in the model input even when their measured expression is zero.

## Example data

The GSE278572 example contains raw RNA and ADT from 15,525 Non-Targeting reference cells and 13,082 query cells with CRISPRi knockdown of MED12, CBFB, or PRDM1. The benchmark evaluates CD25, CD95, CD127, TIGIT, and CD69. Place each split's `rna.h5ad` and `adt.h5ad` in its `reference/` or `query/` subdirectory under `downstream/perturbation/example_data/GSE278572/`. The example's `protected_genes.json` is included. [Download from Google Drive](https://drive.google.com/drive/folders/1gvhJP635IPzDwaDAlnu4U4Y6Xgz6fBEU?usp=drive_link)

Run the commands from the repository root in the activated `scExpressor` environment. The workflow preprocesses the raw H5AD inputs automatically. 

In both modes, optional query ADT defines the measured panel for evaluation. Those protein values are masked during prediction.

```bash
workflow=downstream/perturbation
example_data="$workflow/example_data/GSE278572"
```

## Predict with the control-fine-tuned checkpoint

Load the benchmark's control-fine-tuned weights `scExpressor_2.6M_control.pt` directly using `--mode zero-shot`.

```bash
bash "$workflow/run_perturbation.sh" \
    --mode zero-shot \
    --query-rna "$example_data/query/rna.h5ad" \
    --query-adt "$example_data/query/adt.h5ad" \
    --protected-genes "$example_data/protected_genes.json" \
    --checkpoint /path/to/scExpressor_2.6M_control.pt \
    --prediction-batch-size 42 \
    --output-dir results/perturbation-control-prediction
```

## Fine-tune on controls

Start from the pretrained `scExpressor_3.2M.pt`, fine-tune on the paired control cells, and use the updated model to predict proteins in the perturbed query.

```bash
bash "$workflow/run_perturbation.sh" \
    --mode finetune \
    --reference-rna "$example_data/reference/rna.h5ad" \
    --reference-adt "$example_data/reference/adt.h5ad" \
    --query-rna "$example_data/query/rna.h5ad" \
    --query-adt "$example_data/query/adt.h5ad" \
    --protected-genes "$example_data/protected_genes.json" \
    --checkpoint /path/to/scExpressor_3.2M.pt \
    --output-dir results/perturbation-finetune
```

## Outputs

Files are written to `--output-dir`.

| File | Contents |
| --- | --- |
| `adt_predictions.pt` and `prediction_labels.json` | Query protein predictions and their cell and protein order. |
| `finetuned_model.pt` | Control-fine-tuned checkpoint from `--mode finetune`. |
| `adt_ground_truth.pt` | Preprocessed query ADT in prediction order when query ADT is supplied. |
| `protein_pearson_scores.json` and `metrics.txt` | Pearson correlations for the measured query panel and their mean in `metrics.txt`. |
| `adt_cross_embeddings.pt` | Cross-attention embeddings in prediction order when `--save-embeddings` is enabled. |
| `preprocessed/` and `log.txt` | Preprocessed inputs for the requested splits and the run log. |
