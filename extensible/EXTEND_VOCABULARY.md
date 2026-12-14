# Add proteins to the scExpressor vocabulary

Assign each new protein to a reserved slot in the pretrained extensible model. The preparation script uses the base vocabulary and ADT name mapping in `assets/base/` and preserves all existing slot IDs. The pretrained model has 500 slots, with 113 available for additional proteins.

Run the commands from the repository root. The [Tonsil protein table](assets/tonsil/proteins.tsv), [structure-aware FASTA](assets/tonsil/structure_aware.fasta), and [per-protein SaProt embeddings](assets/tonsil/new_proteins_saprot_embeddings.pt) illustrate the formats. The [Tonsil examples](README.md#examples) already load their expanded vocabulary and aligned embeddings.

## 1. List the proteins

Prepare a TSV with the canonical `protein_name` and `uniprot_id` for each added protein. Use the optional `aliases` column for the names in your ADT files. Separate multiple aliases with `|`.

| protein_name | uniprot_id | aliases |
| --- | --- | --- |
| PCNA | P12004 | PCNA-1 |
| Vimentin | P08670 | VIM\|VIM-1 |

```bash
example=extensible
work_dir=results/custom-proteins
mkdir -p "$work_dir"
cp "$example/assets/tonsil/proteins.tsv" "$work_dir/proteins.tsv"
```

Replace the example rows with your proteins and ADT names. For `learned` spatial fine-tuning, the UniProt IDs can be left blank, and you can go to step 3.

## 2. Extract SaProt embeddings

Set up the official SaProt environment and download the `SaProt_650M_AF2` model directory. Use the same SaProt checkpoint and pooling as the bundled example to match scExpressor's pretrained projection. The extraction script mean-pools the final residue embeddings into one 1,280-dimensional vector per protein. [Official SaProt embedding instructions](https://github.com/westlake-repl/Saprot#get-protein-embeddings) · [SaProt checkpoint](https://huggingface.co/westlake-repl/SaProt_650M_AF2)

Use Foldseek to convert each matched protein structure into a structure-aware sequence. For AlphaFold structures saved as `<UniProt ID>.cif` with chain A, the following command builds the FASTA. Use the chain matching the intended protein for other structures. [Official SaProt structure conversion instructions](https://github.com/westlake-repl/Saprot#convert-protein-structure-into-structure-aware-sequence)

```bash
saprot_code=/path/to/SaProt
saprot_checkpoint=/path/to/SaProt_650M_AF2
structure_dir=/path/to/alphafold_structures
foldseek=/path/to/foldseek

PYTHONPATH="$saprot_code${PYTHONPATH:+:$PYTHONPATH}" python - \
    "$work_dir/proteins.tsv" "$structure_dir" "$foldseek" "$work_dir/structure_aware.fasta" <<'PY'
import csv
from pathlib import Path
import sys

from utils.foldseek_util import get_struc_seq

table, structures, foldseek, output = sys.argv[1:]
with open(table, encoding="utf-8-sig", newline="") as handle:
    rows = csv.DictReader(handle, delimiter="\t")
    accessions = dict.fromkeys(row["uniprot_id"].strip().upper() for row in rows)

with open(output, "w", encoding="utf-8") as handle:
    for accession in accessions:
        cif = Path(structures) / f"{accession}.cif"
        _, _, combined = get_struc_seq(foldseek, str(cif), ["A"], plddt_mask=True)["A"]
        handle.write(f">{accession}\n{combined}\n")
PY

python "$example/extract_saprot_embeddings.py" \
    --fasta "$work_dir/structure_aware.fasta" \
    --saprot-code "$saprot_code" \
    --saprot-checkpoint "$saprot_checkpoint" \
    --output "$work_dir/new_proteins_saprot_embeddings.pt"
```

For the bundled Tonsil panel, you can pass `assets/tonsil/structure_aware.fasta` directly to the extractor or use the provided embeddings in step 3. Add `--device cpu` to run extraction on the CPU.

## 3. Build the expanded vocabulary

Use the scExpressor environment for preparation and prediction. For SaProt initialization, pass the extracted embeddings. The script writes each vector into the row for its assigned slot and marks that row in `has_saprot`.

```bash
assets="$work_dir/saprot"
python "$example/prepare_vocabulary.py" \
    --protein-table "$work_dir/proteins.tsv" \
    --new-protein-embedding saprot \
    --saprot-embeddings "$work_dir/new_proteins_saprot_embeddings.pt" \
    --output-dir "$assets"
```

For the bundled panel, `"$example/assets/tonsil/new_proteins_saprot_embeddings.pt"` is a ready-to-use input for `--saprot-embeddings`.

For learnable token embeddings, run the following command. Spatial fine-tuning uses the checkpoint's reserved token embeddings and the base SaProt alignment.

```bash
learned_assets="$work_dir/learned"
python "$example/prepare_vocabulary.py" \
    --protein-table "$work_dir/proteins.tsv" \
    --new-protein-embedding learned \
    --output-dir "$learned_assets"
```

Use a new output directory for each asset set.

| Output | Use |
| --- | --- |
| `adt_vocabulary.pickle` | Protein names and slot IDs for `--adt-vocabulary`. |
| `adt_name_mapping.pickle` | Mapping from ADT feature names to protein names for `--adt-name-mapping`. |
| `saprot_alignment.pt` | Slot-aligned vectors and availability flags for `--saprot-alignment`. Generated in SaProt mode. |
| `new_protein_assignment.tsv` | Added proteins and their slot IDs. Pass it to `--target-proteins` to evaluate all additions or supply a separate list to select a subset. |

## 4. Run with the expanded vocabulary

For SaProt zero-shot evaluation, supply the paired query RNA and ADT files. The runner masks the measured target proteins and uses their values for evaluation. The remaining measured query proteins provide context.

```bash
torchrun --standalone --nproc-per-node=1 "$example/run_extensible.py" zero-shot \
    --query-rna /path/to/query_rna.h5ad \
    --query-adt /path/to/query_adt.h5ad \
    --adt-vocabulary "$assets/adt_vocabulary.pickle" \
    --adt-name-mapping "$assets/adt_name_mapping.pickle" \
    --saprot-alignment "$assets/saprot_alignment.pt" \
    --target-proteins "$assets/new_protein_assignment.tsv" \
    --output-dir results/custom-zero-shot
```

### Spatial fine-tuning with a paired reference

The spatial fine-tuning commands are in the **Spatial fine-tuning with a paired reference** section of [README.md](README.md).
