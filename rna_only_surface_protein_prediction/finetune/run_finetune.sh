#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --reference-rna FILE --reference-adt FILE --query-rna FILE [--query-adt FILE] --checkpoint FILE --output-dir DIR [--model-config FILE] [--training-config FILE]" >&2
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
preprocess_dir="$repo_dir/preprocess"
python_bin="${PYTHON:-python}"
model_config="$repo_dir/scexpressor_model/model_config.json"
training_config="$repo_dir/scexpressor_model/training_config.json"
reference_rna=""
reference_adt=""
query_rna=""
query_adt=""
checkpoint=""
output_dir=""
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --reference-rna|--reference-adt|--query-rna|--query-adt|--checkpoint|--output-dir|--model-config|--training-config)
            if (( $# < 2 )); then usage; exit 2; fi
            case "$1" in
                --reference-rna) reference_rna="$2" ;;
                --reference-adt) reference_adt="$2" ;;
                --query-rna) query_rna="$2" ;;
                --query-adt) query_adt="$2" ;;
                --checkpoint) checkpoint="$2" ;;
                --output-dir) output_dir="$2" ;;
                --model-config) model_config="$2" ;;
                --training-config) training_config="$2" ;;
            esac
            shift 2 ;;
        *) usage; exit 2 ;;
    esac
done
if [[ ! -f "$reference_rna" || ! -f "$reference_adt" || ! -f "$query_rna" || ! -f "$checkpoint" || ! -f "$model_config" || ! -f "$training_config" || -z "$output_dir" || ( -n "$query_adt" && ! -f "$query_adt" ) ]]; then
    usage
    exit 2
fi

asset_path() {
    "$python_bin" -c 'import json, sys; from pathlib import Path; p = Path(sys.argv[1]).resolve(); print(p.parent / json.loads(p.read_text())["assets"][sys.argv[2]])' "$model_config" "$1"
}

gene_vocab="$(asset_path gene_vocabulary)"
adt_vocab="$(asset_path adt_vocabulary)"
adt_mapping="$(asset_path adt_name_mapping)"
preprocessed="$output_dir/preprocessed"
preprocess_rna() {
    "$python_bin" "$preprocess_dir/process_gene.py" \
        --input_file "$1" --output_file "$2" --vocab_file "$gene_vocab"
}
preprocess_adt() {
    "$python_bin" "$preprocess_dir/preprocess_protein.py" \
        --input_file "$1" --output_file "$2" --adt_name_mapping "$adt_mapping" --adt_vocabulary "$adt_vocab"
}

preprocess_rna "$reference_rna" "$preprocessed/reference_rna.h5ad"
preprocess_adt "$reference_adt" "$preprocessed/reference_adt.h5ad"
preprocess_rna "$query_rna" "$preprocessed/query_rna.h5ad"
args=(--reference-rna "$preprocessed/reference_rna.h5ad" --reference-adt "$preprocessed/reference_adt.h5ad" --query-rna "$preprocessed/query_rna.h5ad"
      --checkpoint "$checkpoint" --output-dir "$output_dir" --model-config "$model_config" --training-config "$training_config")
if [[ -n "$query_adt" ]]; then
    preprocess_adt "$query_adt" "$preprocessed/query_adt.h5ad"
    args+=(--query-adt "$preprocessed/query_adt.h5ad" --target-adt-file "$query_adt")
fi
"$python_bin" "$script_dir/finetune.py" "${args[@]}"
