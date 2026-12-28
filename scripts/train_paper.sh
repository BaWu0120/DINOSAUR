#!/usr/bin/env bash
# Run from the repository root with the extraction environment active.
set -euo pipefail
inputs=${1:?Usage: bash scripts/train_paper.sh INPUT_DIRECTORY [RUN_DIRECTORY]}
run=${2:-work/paper-training}
python src/build_mixed_data.py --inputs "$inputs"
for fasta in "$inputs/mRNA/mrna.fasta" "$inputs/ncRNA/219.fasta"; do
    python src/extract_rinalmo_spp.py "$fasta" "$run/features/BPO" --batch 8
    python src/extract_ernierna_spp.py "$fasta" "$run/features/CCO" --batch 32 --group 64
done
python src/extract_rinalmo_spp_head.py "$inputs/ncRNA/219.fasta" "$run/features/MFO" --batch 8
args=(--inputs "$inputs" --features "$run/features" --output "$run/models")
python src/train.py --config BPO "${args[@]}"
python src/train.py --config CCO "${args[@]}"
python src/train.py --config CCO --finetune "${args[@]}"
python src/train.py --config MFO "${args[@]}"
