# DINOSAUR

DINOSAUR predicts Gene Ontology (GO) functions of non-coding RNAs. This benchmark reproduces the final DINOSAUR scores on the 422 paper targets using the repository's SPPNet and fixed-weight fusion implementation.

## Run the paper benchmark on CPU

Use Python 3.12 and a fresh environment. Download the two files below from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2). Keep both ZIP archives intact in a directory named `assets` next to this README.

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
| CC | 222 | 0.851 | 0.50 | 0.799 | 0.50 |
| MF | 97 | 0.732 | 0.48 | 0.623 | 0.48 |

The program writes `work/benchmark/summary.tsv`, the fused scores before evaluator propagation in `*_fused.tsv`, and per-threshold metrics in `*_thresholds.tsv`. A nonzero exit status indicates a failure, including a discrepancy in any reference count or score rounded to three decimals.

## Computation

1. Load the test IDs and fixed feature vectors in FASTA order. For each aspect, average the sigmoid probabilities from the five checkpoints using the exact vocabulary order in [data/terms](data/terms/README.md).
2. Keep DNN scores above 0.001 and up to 500 terms per RNA. Fuse with the archived BLAST-kNN scores using DNN weights of 0.55 for BP and 0.50 for CC and MF. Apply the same score cutoff and top-500 limit after fusion.
3. Use CAFA-evaluator 1.3.0 with max propagation after fusion, CAFA normalization and the fixed ncRNA training weights in `src/IA.txt`. Maximize unweighted and IA-weighted F independently over thresholds 0.01 through 0.99 in increments of 0.01. Expected values are used only for the final check.

The run computes model predictions, fusion and evaluation. Language-model feature extraction and BLAST-kNN searches are cached. This benchmark covers the final method on the paper dataset. Training, new FASTA files, baseline comparisons and bootstrap uncertainty are outside this verification. See the [workflow status](docs/legacy-preview.md) for training prerequisites and the historical preview.

## Extract features from FASTA

See [the extraction guide](docs/extraction.md) for the separate GPU environment, pinned weights, three commands and known numerical differences. This step is optional for the CPU benchmark. End-to-end retraining is still under validation.

See [prediction and evaluation](docs/prediction.md) for BLAST-kNN, fusion and scoring new queries.

## Train the classification heads

Download [training_inputs.zip](https://ndownloader.figshare.com/files/73112908) (34.47 MB) from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2) and follow the [training guide](docs/training.md). The archive includes RNA sequences, annotations, five-fold splits, GO terms, IA weights and a label builder. Obtain the pretrained RiNALMo and ERNIE-RNA backbones separately for feature extraction.

## Data and licensing

See [data provenance](data/README.md) and [code license](LICENSE). Third-party data retain their respective terms. The [Figshare deposit](https://doi.org/10.6084/m9.figshare.35494450) contains the model checkpoints, cached test inputs and training data.
