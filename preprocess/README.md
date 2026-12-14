# RNA and ADT preprocessing

These scripts prepare human RNA and antibody-derived tag (ADT) AnnData files for scExpressor. Run the commands from the repository root in the `scExpressor` environment or in a Python 3.10 environment with AnnData, NumPy, pandas, Scanpy, and SciPy. [Installation](../README.md#installation)

## RNA preprocessing

Put human gene names in `adata.var_names`. The script reads counts from `layers["raw"]`, `layers["counts"]`, or `X`, in that order.

```bash
python preprocess/process_gene.py \
    --input_file /path/to/rna.h5ad \
    --output_file results/preprocessed/rna.h5ad \
    --vocab_file preprocess/vocab.json
```

Use the vocabulary distributed with the model. Each output argument specifies the full `.h5ad` path. The scripts create missing output directories and replace existing output files at those paths.

### RNA preprocessing configuration

Pass `--config path/to/settings.json` to override individual RNA preprocessing settings.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `filter_gene_by_counts` | 20 | Minimum total counts per gene |
| `filter_cell_by_counts` | 200 | Minimum total counts per cell after gene filtering |
| `normalize_total` | 10000 | Target total counts per cell |
| `log1p` | true | Apply the natural log of one plus expression |
| `binning` | 51 | Number of per-cell expression bins, including the zero bin |
| `subset_hvg` | 0 | Number of highly variable genes to retain. Zero keeps all genes after filtering |

The script keeps the first occurrence of each gene and filters genes against the vocabulary before applying count thresholds. With the default settings, the output contains `X_normed`, `X_log1p`, and `X_binned` in `layers`, and per-cell bin boundaries in `obsm["bin_edges"]`. Inputs that already contain `layers["X_binned"]` retain their existing preprocessing layers after gene matching.

## ADT preprocessing

The standard mode prepares a measured ADT panel for scExpressor.

```bash
python preprocess/preprocess_protein.py \
    --input_file /path/to/adt.h5ad \
    --output_file results/preprocessed/adt.h5ad
```

The script reads the first available count source in this order: `layers["raw"]`, `layers["counts"]`, and `X`. It applies total-count normalization, `log1p`, and feature scaling to the input panel before aligning ADT names and retaining the first occurrence of each aligned feature. The output preserves cell metadata and uses the model vocabulary's column order, with zeros for protein features absent from the input.

The script loads both dictionaries from its own directory by default:

- [`adt_name_mapping.pickle`](adt_name_mapping.pickle) maps input ADT feature names to the model's standard protein names. Use `--adt_name_mapping` to specify another mapping.
- [`adt_vocabulary.pickle`](adt_vocabulary.pickle) defines the model's protein names and output column order. Use `--adt_vocabulary` to specify another vocabulary.

## Perturbation RNA preprocessing

Pass `--protected_genes_file` to keep listed genes that match the model vocabulary even when their total counts fall below the gene count threshold. The file accepts a JSON array of gene names or a JSON object keyed by gene name. The cell count threshold and the subsequent normalization, log transformation, and binning follow the RNA configuration.

```bash
python preprocess/process_gene.py \
    --input_file /path/to/perturbation_rna.h5ad \
    --output_file results/preprocessed/perturbation_rna.h5ad \
    --vocab_file preprocess/vocab.json \
    --protected_genes_file /path/to/protected_perturb_genes.json
```
