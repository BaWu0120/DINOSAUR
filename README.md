# DINOSAUR

DINOSAUR predicts Gene Ontology (GO) terms from non-coding RNA sequences. It combines RNA language model predictions with annotations from BLASTn matches for biological process (BP), cellular component (CC) and molecular function (MF).

| Task | Files to download from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2) | Environment |
|---|---|---|
| [Reproduce the published scores](#run-the-paper-benchmark-on-cpu) | [models.zip](https://ndownloader.figshare.com/files/73032292) and [benchmark.zip](https://ndownloader.figshare.com/files/73032289) | Python 3.12, CPU |
| [Predict functions for new RNA sequences](docs/prediction.md) | [models.zip](https://ndownloader.figshare.com/files/73032292) and your own transcript FASTA | Linux, Python 3.11, NVIDIA GPU, BLAST+ |
| [Train five folds from RNA sequences](docs/training.md) | [training_inputs.zip](https://ndownloader.figshare.com/files/73112908) | Linux, Python 3.11, NVIDIA GPU |

Run commands from the repository root. For prediction and training, follow the [GPU setup](docs/extraction.md) to obtain RiNALMo and ERNIE-RNA. The CPU benchmark uses cached features and BLAST-kNN scores for the 422 test RNAs.

## Run the paper benchmark on CPU

Use Python 3.12 and a fresh environment. Keep both ZIP archives intact in a directory named `assets` next to this README.

| File | Size | Contents |
|---|---:|---|
| [models.zip](https://ndownloader.figshare.com/files/73032292) | 1.40 GB | Five trained SPPNet checkpoints for each of BP, CC and MF |
| [benchmark.zip](https://ndownloader.figshare.com/files/73032289) | 118 MB | Pooled features for 422 RNAs in each aspect, BLAST-kNN scores, sequence identities and GO release 2025-06-01 |

The script verifies SHA-256 digests before loading model weights. No GPU, backbone downloads, BLAST installation or training data preparation is required.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python.exe scripts/benchmark.py
```

### Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-benchmark.txt
.venv/bin/python scripts/benchmark.py
```

You can pass `--assets /path/to/archives` or change the output directory with `--out /path/to/results`. Each run replaces its own result files. Use separate output directories to compare runs.

## Expected results

| Aspect | Annotated RNAs | Fmax | Threshold | wFmax | Threshold |
|---|---:|---:|---:|---:|---:|
| BP | 395 | 0.600 | 0.21 | 0.489 | 0.19 |
| CC | 222 | 0.852 | 0.54 | 0.799 | 0.54 |
| MF | 97 | 0.732 | 0.48 | 0.623 | 0.48 |

The program writes `work/benchmark/summary.tsv`, the fused scores before evaluator propagation in `*_fused.tsv`, and per-threshold metrics in `*_thresholds.tsv`. A nonzero exit status indicates a failure, including a discrepancy in any reference count or score rounded to three decimals.

## Computation

1. Load the test IDs and fixed feature vectors in FASTA order. Use the same [GO term order](data/terms/README.md) across all five checkpoints. For each RNA–term pair, average the five sigmoid probabilities for BP and MF. For CC, discard one lowest and one highest probability and average the remaining three.
2. Keep DNN scores above 0.001 and up to 500 terms per RNA. Fuse with the archived BLAST-kNN scores using DNN weights of 0.55 for BP and 0.50 for CC and MF. Apply the same score cutoff and top-500 limit after fusion.
3. Use CAFA-evaluator 1.3.0 with max propagation after fusion, CAFA normalization and the fixed ncRNA training weights in `src/IA.txt`. Maximize unweighted and IA-weighted F independently over thresholds 0.01 through 0.99 in increments of 0.01. Expected values are used only for the final check.

The table gives reference values for the archived models and inputs. A separate Linux run trained all five folds from the supplied sequences and predicted all 422 test RNAs from FASTA. Retraining can change individual scores and optimal thresholds.

## Data and licensing

See [data provenance](data/README.md) and [code license](LICENSE). Third-party data retain their respective terms. The [Figshare deposit](https://doi.org/10.6084/m9.figshare.35494450) contains the model checkpoints, cached test inputs and training data.
