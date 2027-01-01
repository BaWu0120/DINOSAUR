# Predict and evaluate RNA queries

Start in the repository root on Linux with a transcript FASTA. To reproduce the paper scores with cached features, use the [CPU benchmark](../README.md).

## Environment

Complete the [extraction setup](extraction.md) for both backbones and activate that Python 3.11 environment. Install the following additional dependencies.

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
```

## Choose a model directory

For the released models, download [models.zip](https://ndownloader.figshare.com/files/73032292) from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2) to `assets/models.zip`. Extract the archive once into a fresh directory. Keep the ZIP for the CPU benchmark.

```bash
(
  cd assets &&
  tr -d '\r' < ../benchmark.sha256 | grep -F '  models.zip' | sha256sum -c - &&
  python -m zipfile -e models.zip released
) && export DINOSAUR_MODEL_DIR="$PWD/assets/released/work/models"
```

For [models you trained](training.md), set `DINOSAUR_MODEL_DIR` to the training output instead.

```bash
export DINOSAUR_MODEL_DIR="$PWD/work/paper-training/models"
```

## Run prediction

Replace `query.fasta` with your transcript file. To evaluate the paper test set, use `data/test/233.fasta` here and `data/test/233.tsv` in the evaluation command below.

```bash
export DINOSAUR_WORK="$PWD/work/query-run"
bash scripts/reproduce.sh query.fasta
```

Use unique FASTA record IDs that are safe filenames. Choose a new work directory for each run to preserve earlier predictions. The wrapper builds aspect-specific databases from data/train/219.fasta and 219.tsv using --db-only. It extracts query features, combines fold predictions and runs BLAST-kNN. BP and MF use the arithmetic mean. CC requires all five folds and averages the middle three probabilities for each RNA–term pair. The wrapper merges the intermediate files from each aspect and runs fixed-weight fusion once.

Use **work/query-run/pred_all/InterLabelGO+.tsv** for evaluation. The BPO, CCO and MFO directories contain the DNN scores (`InterLabelGO.tsv`), BLAST-kNN scores (`AlignmentKNN_RNA.tsv`) and sequence identities (`rna_seqid.tsv`). Ignore any `InterLabelGO+.tsv` left in these directories by older runs.

## BLAST-kNN voting

For each query and GO aspect, BLASTn returns up to 200 targets. Keep the highest-bit-score alignment per target. Each retained target contributes a weight of `bitscore * (nident / max(qlen, slen))` without intermediate rounding. A term receives the sum of weights supporting it divided by the total weight of all retained targets, including those without a matching label. The top five distinct targets by bit score are used only for the separate MaxSeqID statistic. Fixed-weight fusion does not use MaxSeqID.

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
