# RNA-only surface-protein prediction

scExpressor predicts human cell-surface protein abundance from query RNA. Zero-shot prediction uses a pretrained checkpoint directly. Reference-based fine-tuning adapts the checkpoint on paired RNA and ADT from a reference dataset before predicting on a separate query.

## Example data

The GSE100866 example uses PBMC-Stoeckius as the paired reference and CBMC-Stoeckius as the query. To evaluate transfer in the other direction, swap the two datasets. Download the raw RNA and ADT H5AD files and the pretrained checkpoint, then place the H5AD files under the shared `example_data/` directory. [Download from Google Drive](https://drive.google.com/drive/folders/1gvhJP635IPzDwaDAlnu4U4Y6Xgz6fBEU?usp=drive_link)

```text
example_data/
├── GSE100866_CBMC-Stoeckius/
│   ├── rna.h5ad
│   └── adt.h5ad
└── GSE100866_PBMC-Stoeckius/
    ├── rna.h5ad
    └── adt.h5ad
```

Run the commands from the repository root with the `scExpressor` environment activated. Set `checkpoint` to the downloaded `scExpressor_3.2M.pt`. Both launch scripts accept raw H5AD files and preprocess them automatically. 

```bash
workflow=rna_only_surface_protein_prediction
reference="$workflow/example_data/GSE100866_PBMC-Stoeckius"
query="$workflow/example_data/GSE100866_CBMC-Stoeckius"
checkpoint=/path/to/scExpressor_3.2M.pt
```

## Zero-shot prediction

```bash
bash "$workflow/zero_shot/run_zero_shot.sh" \
    --rna "$query/rna.h5ad" \
    --adt "$query/adt.h5ad" \
    --checkpoint "$checkpoint" \
    --output-dir results/rna_only_zero_shot
```

## Reference-based fine-tuning

```bash
bash "$workflow/finetune/run_finetune.sh" \
    --reference-rna "$reference/rna.h5ad" \
    --reference-adt "$reference/adt.h5ad" \
    --query-rna "$query/rna.h5ad" \
    --query-adt "$query/adt.h5ad" \
    --checkpoint "$checkpoint" \
    --output-dir results/rna_only_finetune
```

Query ADT is optional and supplies ground truth for evaluation. Its measured protein values are masked during prediction. Omit `--adt` for zero-shot or `--query-adt` for fine-tuning to predict from query RNA alone.

## Outputs

| File | Contents |
| --- | --- |
| `adt_predictions.pt` and `prediction_labels.json` | Predicted protein abundances and the corresponding cell and protein order. |
| `adt_ground_truth.pt` | Processed query ADT in prediction order. Evaluation only. |
| `adt_cross_embeddings.pt` | Protein cross-attention embeddings in prediction order. Saved by default for evaluation. |
| `protein_pearson_scores.json` and `metrics.txt` | Pearson correlations for the measured query panel and their mean. Evaluation only. |
| `finetuned_model.pt` | Model weights after reference fine-tuning. |
| `preprocessed/` and `log.txt` | Processed inputs and the run log. |

The fine-tuning notebook plots the evaluation results. Set `result_dir` and `raw_query_adt` in its first configuration cell to use a different run. [Evaluation notebook](finetune/scExpressor.ipynb)
