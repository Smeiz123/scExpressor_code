# Missing protein imputation

scExpressor imputes potentially under-detected protein signals using RNA and the remaining antibody-derived tag (ADT) measurements from the same cell. Run the commands from the repository root in the activated `scExpressor` environment. The workflow preprocesses the raw H5AD inputs automatically. 

## Example data

Simulation uses the same paired raw CBMC-Stoeckius (GSE100866) RNA and ADT as the RNA-only workflow. The recovery example uses 64 paired BMMC-Granja (GSE139369) cells with measured ADT zeros. Place the BMMC `rna.h5ad` and `adt.h5ad` under `downstream/missing_imputation/example_data/GSE139369_BMMC-Granja_64cells/`.  [Download from Google Drive](https://drive.google.com/drive/folders/1gvhJP635IPzDwaDAlnu4U4Y6Xgz6fBEU?usp=drive_link)

```bash
workflow=downstream/missing_imputation
cbmc=rna_only_surface_protein_prediction/example_data/GSE100866_CBMC-Stoeckius
bmmc="$workflow/example_data/GSE139369_BMMC-Granja_64cells"
checkpoint=/path/to/scExpressor_3.2M.pt
```

## Simulation on CBMC-Stoeckius (GSE100866)

Simulation sets selected low-abundance nonzero ADT counts to zero. To prevent held-out counts from affecting model input preprocessing, the workflow preprocesses the zeroed ADT for fine-tuning and inference and separately preprocesses the complete ADT for evaluation.

```bash
bash "$workflow/run_missing_imputation.sh" \
    --mode simulation \
    --rna "$cbmc/rna.h5ad" \
    --adt "$cbmc/adt.h5ad" \
    --checkpoint "$checkpoint" \
    --output-dir results/missing-imputation-cbmc
```

## Recovery on measured data

Use this mode to recover potentially under-detected protein signals in real CITE-seq data. The workflow imputes existing zero counts in the measured ADT panel, where the true abundances are unknown.

```bash
bash "$workflow/run_missing_imputation.sh" \
    --mode recovery \
    --rna "$bmmc/rna.h5ad" \
    --adt "$bmmc/adt.h5ad" \
    --checkpoint "$checkpoint" \
    --output-dir results/missing-imputation-recovery
```

## Outputs

Files are written to `--output-dir`.

| File | Contents |
| --- | --- |
| `imputed_adt.h5ad` | Processed ADT matrix with predictions filled in at the masked entries. |
| `imputation_mask.npz` | Boolean mask of imputed entries and corresponding cell and protein labels. |
| `adt_predictions.pt` and `prediction_labels.json` | Prediction tensor and its cell and protein order. |
| `finetuned_model.pt` | Fine-tuned model checkpoint. |
| `adt_cross_embeddings.pt` | Cross-attention embeddings in prediction order. Saved by default in simulation or with `--save-embeddings`. |
| `adt_ground_truth.pt` | Preprocessed complete ADT in prediction order. Simulation only. |
| `protein_pearson_scores.json` and `metrics.txt` | Per-protein Pearson correlations at masked entries, plus their mean and global RMSE in `metrics.txt`. Simulation only. |
| `preprocessed/` and `log.txt` | Preprocessed RNA and observed ADT inputs, plus the run log. Simulation also saves the preprocessed complete ADT. |
