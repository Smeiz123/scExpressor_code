#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --rna FILE [--adt FILE] --checkpoint FILE --output-dir DIR [--config FILE]" >&2
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
preprocess_dir="$repo_dir/preprocess"
python_bin="${PYTHON:-python}"
config="$repo_dir/scexpressor_model/model_config.json"
rna=""
adt=""
checkpoint=""
output_dir=""

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --rna|--adt|--checkpoint|--output-dir|--config)
            if (( $# < 2 )); then usage; exit 2; fi
            case "$1" in
                --rna) rna="$2" ;;
                --adt) adt="$2" ;;
                --checkpoint) checkpoint="$2" ;;
                --output-dir) output_dir="$2" ;;
                --config) config="$2" ;;
            esac
            shift 2 ;;
        *) usage; exit 2 ;;
    esac
done

if [[ ! -f "$rna" || ! -f "$checkpoint" || -z "$output_dir" || ! -f "$config" || ( -n "$adt" && ! -f "$adt" ) ]]; then
    usage
    exit 2
fi

asset_path() {
    "$python_bin" -c 'import json, sys; from pathlib import Path; p = Path(sys.argv[1]).resolve(); print(p.parent / json.loads(p.read_text())["assets"][sys.argv[2]])' "$config" "$1"
}

vocab="$(asset_path gene_vocabulary)"
processed_rna="$output_dir/preprocessed/processed_query_rna.h5ad"
"$python_bin" "$preprocess_dir/process_gene.py" \
    --input_file "$rna" --output_file "$processed_rna" --vocab_file "$vocab"

inference_args=(--rna-file "$processed_rna" --checkpoint "$checkpoint" --output-dir "$output_dir" --config "$config")
if [[ -n "$adt" ]]; then
    processed_adt="$output_dir/preprocessed/processed_query_adt.h5ad"
    adt_vocab="$(asset_path adt_vocabulary)"
    adt_mapping="$(asset_path adt_name_mapping)"
    "$python_bin" "$preprocess_dir/preprocess_protein.py" \
        --input_file "$adt" --output_file "$processed_adt" \
        --adt_name_mapping "$adt_mapping" --adt_vocabulary "$adt_vocab"
    inference_args+=(--adt-file "$processed_adt" --target-adt-file "$adt")
fi

"$python_bin" "$script_dir/zero_shot.py" "${inference_args[@]}"
