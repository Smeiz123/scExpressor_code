# Protein feature expansion

scExpressor extends an existing CITE-seq antibody panel using paired RNA and ADT measurements from the same cells.

- **Level 1 proteins** are the measured proteins in the input panel. They are used for fine-tuning and provide cell-specific context during prediction.
- **Level 2 proteins** are the additional target proteins whose abundances scExpressor predicts for the same cells.

Run the commands from the repository root in the activated `scExpressor` environment. The workflow preprocesses the raw H5AD inputs automatically.

## Example data

The examples use PBMC-He (GSE253721) from the paper. Place `rna.h5ad`, `adt_full.h5ad` (18 proteins), and `adt_level1.h5ad` (10 proteins) under `downstream/feature_expansion/example_data/GSE253721_PBMC-He/`. The eight Level 2 targets are listed in `level2_proteins.json`. [Download from Google Drive](https://drive.google.com/drive/folders/1gvhJP635IPzDwaDAlnu4U4Y6Xgz6fBEU?usp=drive_link)

```bash
workflow=downstream/feature_expansion
example_data="$workflow/example_data/GSE253721_PBMC-He"
checkpoint=/path/to/scExpressor_3.2M.pt
```

## Simulation with a complete panel

Supply the full raw ADT panel. The workflow removes Level 2 proteins before preprocessing the model input and preprocesses the full panel separately to obtain ground truth.

```bash
bash "$workflow/run_feature_expansion.sh" \
    --mode simulation \
    --rna "$example_data/rna.h5ad" \
    --adt "$example_data/adt_full.h5ad" \
    --target-proteins "$workflow/level2_proteins.json" \
    --checkpoint "$checkpoint" \
    --output-dir results/feature-expansion-simulation
```

## Prediction from a measured panel

Use this mode to expand an existing CITE-seq panel in practice. Supply the measured Level 1 ADT panel and the names of the unmeasured Level 2 proteins you want to predict. Both modes accept a JSON list or an H5AD feature index for `--target-proteins`.

```bash
bash "$workflow/run_feature_expansion.sh" \
    --mode prediction \
    --rna "$example_data/rna.h5ad" \
    --adt "$example_data/adt_level1.h5ad" \
    --target-proteins "$workflow/level2_proteins.json" \
    --checkpoint "$checkpoint" \
    --output-dir results/feature-expansion-prediction
```

## Outputs

Files are written to `--output-dir`.

| File | Contents |
| --- | --- |
| `adt_predictions.pt` and `prediction_labels.json` | Level 2 predictions and their cell and protein order. |
| `adt_cross_embeddings.pt` | Cross-attention embeddings for each cell and Level 2 protein. |
| `finetuned_model.pt` | Fine-tuned model checkpoint. |
| `adt_ground_truth.pt` | Preprocessed Level 2 measurements in prediction order. Simulation only. |
| `protein_pearson_scores.json` and `metrics.txt` | Per-protein Pearson correlations and their mean in `metrics.txt`. Simulation only. |
| `preprocessed/` and `log.txt` | Preprocessed RNA and Level 1 ADT inputs, plus the run log. |

The evaluation notebook plots simulation results. Set `result_dir` and `raw_adt_path` in its configuration cell to evaluate another run. [Evaluation notebook](scExpressor.ipynb)
