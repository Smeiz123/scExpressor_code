# Extensible scExpressor

## Extensible protein vocabulary

The extensible-vocabulary version of scExpressor supports prediction for proteins outside the original pretraining vocabulary. New proteins are assigned to reserved vocabulary slots. SaProt encodes a protein's amino acid sequence and can incorporate its structure when available. During pretraining of the extensible model, a linear projection is trained on proteins in the original vocabulary with matched SaProt embeddings to align these fixed embeddings with scExpressor's protein embedding space. The learned projection can then be applied to newly added proteins. The model also supports learnable protein-ID embeddings.

![Extensible scExpressor protein vocabulary and SaProt projection](figures/extensible_vocabulary.png)

## scExpressor (spatial)

scExpressor (spatial) builds on the extensible model and adds a graph convolutional network (GCN) between the Cross-Modality Module and the Protein Decoder. The GCN uses a graph built from spot coordinates to refine each spot's protein embeddings with information from neighboring spots.

![scExpressor spatial architecture and spot-neighbor refinement](figures/scexpressor_spatial.png)

## Examples

The examples use the paired Visium CytAssist **Tonsil AddOns** and **Tonsil** datasets. The shared spatial panel contains 31 proteins, including six additions to the original vocabulary (PCNA, Vimentin, KRT5, PAX5, BCL2, and α-SMA).

Download the pretrained extensible checkpoint and the raw example data and place them at the paths below. The base alignment is included in `assets/base/`. The expanded vocabulary, ADT name mapping, target panels, and SaProt embeddings for the examples are included in `assets/tonsil/`. [Project download folder](https://drive.google.com/drive/folders/1gvhJP635IPzDwaDAlnu4U4Y6Xgz6fBEU?usp=drive_link)

```text
extensible/
├── assets/base/SaProt_3.2M.pt
└── example_data/
    ├── Tonsil/
    │   ├── rna.h5ad
    │   └── adt.h5ad
    └── TonsilAddOns/
        ├── rna.h5ad
        └── adt.h5ad
```

Run the commands from the repository root in the activated `scExpressor` environment. Each command uses one GPU and preprocesses the raw H5AD inputs automatically. 

### Spatial fine-tuning with a paired reference

Fine-tune on Tonsil AddOns, then predict the shared panel in Tonsil. The model first adapts to the reference and then trains the spatial graph module. The measured query panel serves as ground truth and is masked during prediction.

The two commands use the same checkpoint, reference, query, and evaluation panel. The embedding option selects how the added proteins are represented.

- `learned` loads the added proteins' token embeddings from the checkpoint's reserved slots and updates them on the paired reference during backbone fine-tuning.
- `saprot` passes the added proteins' fixed SaProt sequence–structure embeddings through the shared projection layer. The projection layer is trainable during backbone fine-tuning.

In both examples, proteins in the original vocabulary with matched SaProt embeddings use the same projection layer. Other original-vocabulary proteins use their token embeddings.

```bash
example=extensible

torchrun --standalone --nproc-per-node=1 "$example/run_extensible.py" spatial-finetune \
    --new-protein-embedding learned \
    --output-dir results/extensible/spatial_learned

torchrun --standalone --nproc-per-node=1 "$example/run_extensible.py" spatial-finetune \
    --new-protein-embedding saprot \
    --output-dir results/extensible/spatial_saprot
```

### SaProt zero-shot without a paired reference

Use the pretrained extensible-vocabulary scExpressor model to predict the six added proteins in Tonsil AddOns. The example masks their measured values and uses RNA and the remaining 29 measured query proteins as input.

```bash
example=extensible
torchrun --standalone --nproc-per-node=1 "$example/run_extensible.py" zero-shot \
    --output-dir results/extensible/zero_shot_saprot
```

Both workflows accept custom `--query-rna`, `--query-adt`, `--target-proteins`, and expanded vocabulary files. Spatial fine-tuning also accepts `--reference-rna` and `--reference-adt`. Supply RNA and ADT as paired H5AD files with matching spot IDs. The spatial workflow requires spot coordinates in `obsm["spatial"]`.

## Add proteins to the vocabulary

For a custom panel, use the [vocabulary extension guide](EXTEND_VOCABULARY.md) to assign new protein slots, update ADT name mappings, and prepare aligned SaProt embeddings. The guide includes the [official SaProt embedding instructions](https://github.com/westlake-repl/Saprot#get-protein-embeddings) and commands that use the bundled Tonsil protein list.

## Outputs

Files are written to `--output-dir`.

| File | Contents |
| --- | --- |
| `best_predicted_protein.h5ad` | Spot-aligned predictions with protein names, ground truth, and query coordinates when available. |
| `best_predicted_adt_data.pt` and `best_true_adt_data.pt` | Predictions and processed measurements in model slot order. |
| `best_model.pt` | Selected model checkpoint from spatial fine-tuning. |
| `best_metrics.json`, `best_pearson_scores.json`, and `best_rmse_scores.json` | Panel-wide and per-protein evaluation metrics. |
| `best_spatial_metrics.json` | Spatial smoothness statistics when query coordinates are available. |
| `best_cross_embeddings.pt` | Protein cross-attention embeddings when `--save-embeddings` is enabled. |
| `processed_rna_test.h5ad`, `processed_adt_test.h5ad`, and `log.txt` | Preprocessed query data and the run log. |
