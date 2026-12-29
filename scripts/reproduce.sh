#!/usr/bin/env bash
# Run feature extraction, local data preparation, prediction, and final fusion.
# This does not train checkpoints or run cafaeval.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/reproduce.sh <input.fasta>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
FASTA="$(realpath "$1")"
WORK="${DINOSAUR_WORK:-$ROOT/work}"
MODEL_DIR="${DINOSAUR_MODEL_DIR:-$WORK/models}"
PRED_ROOT="$WORK/pred"
PRED_ALL="$WORK/pred_all"
QUERY_FEATURES="$WORK/pred_features"
export DINOSAUR_ROOT="$ROOT"
export DINOSAUR_WORK="$WORK"

[[ -s "$FASTA" ]] || { echo "FASTA not found or empty: $FASTA" >&2; exit 2; }
[[ -s "$ROOT/third_party/go.obo" ]] || { echo "Missing $ROOT/third_party/go.obo; run scripts/download_data.sh" >&2; exit 2; }
[[ -s "$ROOT/src/IA.txt" ]] || { echo "Missing IA weights: $ROOT/src/IA.txt" >&2; exit 2; }

for aspect in BPO CCO MFO; do
  case "$aspect" in
    BPO) stage=mixed ;;
    CCO) stage=finetune ;;
    MFO) stage=ncRNA ;;
  esac
  checkpoint_dir="$MODEL_DIR/$aspect"
  if [[ -d "$MODEL_DIR/$stage/$aspect" ]]; then
    checkpoint_dir="$MODEL_DIR/$stage/$aspect"
  fi
  [[ -d "$checkpoint_dir" ]] || { echo "Missing checkpoints: $checkpoint_dir" >&2; exit 2; }
  shopt -s nullglob
  checkpoints=("$checkpoint_dir"/model_*.pt)
  (( ${#checkpoints[@]} > 0 )) || { echo "No model_*.pt checkpoints found in $checkpoint_dir" >&2; exit 2; }
done

mkdir -p "$PRED_ROOT" "$QUERY_FEATURES"
# Extract training features into the configured source directories. Query features
# use separate directories so a repeated FASTA ID cannot reuse a training vector.
"$PYTHON" "$ROOT/src/extract_rinalmo_spp.py" "$ROOT/data/train/219.fasta" "$WORK/database/rinalmo_spp"
"$PYTHON" "$ROOT/src/extract_ernierna_spp.py" "$ROOT/data/train/219.fasta" "$WORK/database/spp_features_chunk"
"$PYTHON" "$ROOT/src/extract_rinalmo_spp_head.py" "$ROOT/data/train/219.fasta" "$WORK/database/rinalmo_embeddings"
"$PYTHON" "$ROOT/src/rna_prepare_data.py" --config BPO --make_db
"$PYTHON" "$ROOT/src/rna_prepare_data.py" --config CCO --make_db
"$PYTHON" "$ROOT/src/rna_prepare_data.py" --config MFO --make_db

"$PYTHON" "$ROOT/src/extract_rinalmo_spp.py" "$FASTA" "$QUERY_FEATURES/BPO"
"$PYTHON" "$ROOT/src/extract_ernierna_spp.py" "$FASTA" "$QUERY_FEATURES/CCO"
"$PYTHON" "$ROOT/src/extract_rinalmo_spp_head.py" "$FASTA" "$QUERY_FEATURES/MFO"

# Scheme A: defer DNN ancestor propagation until evaluation of fused scores.
GPU_ARGS=()
if [[ "${DINOSAUR_USE_GPU:-0}" == "1" ]]; then GPU_ARGS+=(--use_gpu); fi
"$PYTHON" "$ROOT/src/predict.py" --config BPO -w "$PRED_ROOT/BPO" -f "$FASTA" \
  --feature_dir "$QUERY_FEATURES/BPO" --model_dir "$MODEL_DIR" --aspect BPO "${GPU_ARGS[@]}"
"$PYTHON" "$ROOT/src/predict.py" --config CCO -w "$PRED_ROOT/CCO" -f "$FASTA" \
  --feature_dir "$QUERY_FEATURES/CCO" --model_dir "$MODEL_DIR" --aspect CCO "${GPU_ARGS[@]}"
"$PYTHON" "$ROOT/src/predict.py" --config MFO -w "$PRED_ROOT/MFO" -f "$FASTA" \
  --feature_dir "$QUERY_FEATURES/MFO" --model_dir "$MODEL_DIR" --aspect MFO "${GPU_ARGS[@]}"

"$PYTHON" "$ROOT/scripts/merge_aspect_predictions.py" "$PRED_ROOT" "$PRED_ALL"
"$PYTHON" "$ROOT/src/fuse_interlabelgo.py" "$PRED_ALL" --champion

echo "Prediction complete: $PRED_ALL/InterLabelGO+.tsv"
echo "Evaluation: python scripts/evaluate_predictions.py $PRED_ALL/InterLabelGO+.tsv data/test/233.tsv"
