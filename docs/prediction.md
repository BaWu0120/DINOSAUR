# Predict and evaluate RNA queries

Run from the repository root on Linux. For the archived paper scores, use the [CPU benchmark](../README.md). This guide assumes you already have trained heads in the [training layout](training.md) or a flat checkpoint root with BPO, CCO and MFO subdirectories.

## Environment

Complete the [extraction setup](extraction.md) for both backbones and activate that Python 3.11 environment. Install the following additional dependencies. The older iterative-stratification 0.1.6 failed with scikit-learn 1.3.2 in the legacy fold builder.

```bash
python -m pip install scipy==1.11.4 pandas==2.1.4 obonet==1.0.0 networkx==3.2.1 scikit-learn==1.3.2 iterative-stratification==0.1.9
python -m pip check
bash scripts/download_data.sh
```

The download script needs curl or wget. Use the June 1, 2025 GO release in third_party/go.obo. Use a fresh checkout if old ontology caches exist. Install [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html) for Linux (tested with 2.17.0+). Put blastn and makeblastdb on PATH or set DINOSAUR_BLAST_BIN to their directory.

```bash
if [[ -n "${DINOSAUR_BLAST_BIN:-}" ]]; then export PATH="$DINOSAUR_BLAST_BIN:$PATH"; fi
blastn -version
makeblastdb -version
export DINOSAUR_MODEL_DIR="$PWD/work/paper-training/models"
export DINOSAUR_WORK="$PWD/work/query-run"
bash scripts/reproduce.sh query.fasta
```

Use unique FASTA record IDs that are safe filenames. Choose a new work directory for each run to preserve earlier predictions. The wrapper builds aspect-specific databases from data/train/219.fasta and 219.tsv using --db-only. It extracts query features, averages available folds and runs BLAST-kNN. The final fixed-weight fusion file is **work/query-run/pred_all/InterLabelGO+.tsv**. Individual aspect directories contain intermediate outputs.

## BLAST-kNN voting

For each query and GO aspect, BLASTn returns up to 200 targets. Keep the highest-bit-score alignment per target. Each retained target contributes a weight of `bitscore * (nident / max(qlen, slen))` without intermediate rounding. A term receives the sum of weights supporting it divided by the total weight of all retained targets, including those without a matching label. The top five distinct targets by bit score are used only for the separate MaxSeqID statistic. Fixed-weight fusion does not use MaxSeqID.

If you previously ran the top-five voting implementation, rerun prediction in a fresh work directory. The classifiers and archived benchmark inputs are unchanged.

## Optional evaluation

Use matching reference annotations with EntryID, term and aspect columns. Use data/test/233.tsv only for the corresponding paper test set. For a subset, restrict the reference to the selected queries. For unlabeled queries, stop at prediction.

```bash
python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r requirements-benchmark.txt
.venv-eval/bin/python scripts/evaluate_predictions.py \
  "$DINOSAUR_WORK/pred_all/InterLabelGO+.tsv" truth.tsv \
  --cafaeval "$PWD/.venv-eval/bin/cafaeval" --out "$DINOSAUR_WORK/eval"
```

Per-aspect output directories contain separate best unweighted and weighted F scores. CAFA-evaluator applies max propagation to fused scores. The script uses the ncRNA IA file and one CPU thread by default.

## Validation scope

With the full 2,154-record reference FASTA and five real queries, the individual extraction, prediction, alignment, fusion and scoring steps passed using small-run checkpoints. The test used the earlier --make_db workflow. The new --db-only option stops immediately after database creation and skips legacy fold generation. The updated shell wrapper still needs a complete Linux run with BLAST+. These checks do not establish full five-fold retraining results.
