> Historical November preview. The original MF score and pre-fusion propagation settings are obsolete. Use the [current benchmark](../README.md) for paper results.

# DINOSAUR

**D**eep **I**nference for **N**cRNA **O**ntology with **S**patial **A**ggregation and **U**nified **R**epresentation.

DINOSAUR predicts Gene Ontology (GO) functions from ncRNA sequences using RNA language-model embeddings, spatial pyramid pooling (SPP), and a BLAST-kNN homology branch. Scores are fused per aspect and propagated through the GO hierarchy.

> Source preview (2026-11-23). Trained checkpoints and pretraining corpora are not yet publicly available. The packaged inference pipeline has not yet been validated end to end in a clean environment. The manuscript is in preparation.

## Reported results

On the independent, time-based ncRNA test set (422 sequences; UniProt-GOA releases 225 and 233), evaluated with `cafaeval` against GO release 2025-06-01:

| Metric (wFmax) | BP | CC | MF |
|---|---:|---:|---:|
| DINOSAUR | **0.489** | **0.799** | **0.619** |
| Deep branch | 0.473 | 0.767 | 0.582 |
| BLAST-kNN | 0.427 | 0.757 | 0.336 |
| Term-frequency baseline | 0.170 | 0.536 | 0.306 |

These values maximize the IA-weighted F-measure independently over thresholds 0.01 to 0.99 (step 0.01), using CAFA normalization. They are not the weighted scores at the threshold maximizing unweighted F1. All annotated evaluation targets are retained, including targets with no predictions (BP: 395; CC: 222; MF: 97). The reported results were recomputed from the original experimental predictions; they do not constitute an end-to-end validation of this packaged source preview.

Published-method comparisons use the Fmax values reported by those papers on their own benchmarks; those protocols are not directly matched.

## Repository contents

- `src/`: training, prediction, feature extraction, data preparation, fusion, and GO utilities.
- `configs/`: separate BPO, CCO, and MFO configurations.
- `data/`: paper train/test sequences and annotations, with provenance in `data/README.md`.
- `scripts/`: data/backbone notes and pipeline helpers.
- `paths.py`: shared paths. `DINOSAUR_ROOT`, `DINOSAUR_WORK`, `DINOSAUR_CORPORA`, and `DINOSAUR_BLAST_BIN` can override defaults where supported.

## Release assets and current limitations

The source archive does not include trained DINOSAUR checkpoints, pretraining corpora, backbone weights, generated embeddings, BLAST databases, or GO OBO files. The checkpoint and corpus download URLs have **not yet been published**. Until the authors provide public links or distribute these assets, a new user cannot run full inference or reproduce training end to end.

Required assets by task:

| Task | Required assets |
|---|---|
| Feature extraction | RiNALMo weights for BPO/MFO; ERNIE-RNA weights for CCO |
| DINOSAUR prediction | Per-aspect `model_*.pt` checkpoints, per-aspect GO term lists, extracted SPP `.npy` features, and `go.obo` |
| Homology branch | Training sequences/annotations and BLAST+ database built from them |
| Transfer training (BPO/CCO) | mRNA and ncRNA training corpora in the layout expected by `configs/*.py` |
| wFmax/Fmax evaluation | `cafaeval`, GO OBO, IA weights, ground-truth annotations, and prediction files |

The checkpoint files and the corpora must be obtained from the authors until an official public download location is provided. Keep these large or third-party assets outside Git; use the paths described by `paths.py` and each aspect configuration.

## Environment

Python 3.10–3.11 is intended. The paper environment recorded PyTorch 2.1.0 with CUDA 12.1, NumPy 1.26.4, SciPy 1.11.4, pandas 2.1.4, scikit-learn 1.3.2, and transformers 4.36.0. CUDA-enabled PyTorch and `flash-attn` must match the host's CUDA, compiler, and Python ABI; install those according to the official PyTorch/RiNALMo instructions rather than relying on a generic pip command.

```bash
conda create -n dinosaur python=3.11 -y
conda activate dinosaur
# Install the CUDA-matched PyTorch build first, then:
pip install -r requirements.txt
pip install "git+https://github.com/lbcb-sci/RiNALMo.git"
conda install -c bioconda blast
pip install cafaeval  # evaluation only
```

ERNIE-RNA loads model code from Hugging Face with `trust_remote_code=True`; review that repository's code before running the CCO extractor. ViennaRNA is only needed for the secondary-structure ablation. RNA-FM (`fm`) is only needed for the RNA-FM baseline/ablation, not the final BPO/CCO/MFO models.

`bash scripts/download_backbones.sh` only prints the upstream backbone sources; it does not download model weights.

## Aspect-specific configuration

Every entry point that reads the model config requires one aspect. Select the same aspect with `--config`:

```bash
python src/rna_prepare_data.py --config BPO --help
python src/train.py --config BPO --help
python src/predict.py --config BPO --help
```

`BPO` and `MFO` use RiNALMo features; `CCO` uses ERNIE-RNA features. Configurations select only their own aspect to prevent mixing incompatible feature dimensions and model settings. The default asset locations are in `paths.py` and `configs/{BPO,CCO,MFO}.py`. Set `DINOSAUR_WORK` to move generated files off the repository tree.

## Feature extraction

Feature extractors save one SPP vector per FASTA record (`<record-id>.npy`). Use the extractor for the corresponding final model. Before prediction, extract the packaged training FASTA into the configured training feature folders and prepare the label lists and BLAST databases:

```bash
# BPO: RiNALMo uniform chunking (26,880 dimensions)
python src/extract_rinalmo_spp.py data/train/219.fasta work/database/rinalmo_spp
python src/rna_prepare_data.py --config BPO --make_db

# CCO: ERNIE-RNA uniform chunking (16,128 dimensions)
python src/extract_ernierna_spp.py data/train/219.fasta work/database/spp_features_chunk
python src/rna_prepare_data.py --config CCO --make_db

# MFO: RiNALMo 5-prime head truncation (26,880 dimensions)
python src/extract_rinalmo_spp_head.py data/train/219.fasta work/database/rinalmo_embeddings
python src/rna_prepare_data.py --config MFO --make_db
```

`rna_prepare_data.py` packages labels and precomputed vectors; its deprecated `--rna_fm` option is not compatible with the final models. For a query FASTA, extract features into a separate folder to avoid reusing cached training vectors when identifiers overlap.

## Prediction and fusion

After obtaining the checkpoints, GO term lists, feature files, GO OBO, and (if using homology) BLAST databases, run one aspect at a time. The output feature directory can be given explicitly; prediction also expects the aspect's trained GO term list under its configured `TRAIN_DATA_CLEAN_DIR`.

```bash
python src/predict.py --config BPO -w work/pred/BPO -f data/test/233.fasta \
  --feature_dir work/pred_features/BPO --model_dir work/models --aspect BPO --use_gpu --parent_prop
python src/predict.py --config CCO -w work/pred/CCO -f data/test/233.fasta \
  --feature_dir work/pred_features/CCO --model_dir work/models --aspect CCO --use_gpu --parent_prop
python src/predict.py --config MFO -w work/pred/MFO -f data/test/233.fasta \
  --feature_dir work/pred_features/MFO --model_dir work/models --aspect MFO --use_gpu --parent_prop
```

Before those commands, run the matching extractor on the query FASTA to create the indicated `work/pred_features/{BPO,CCO,MFO}` directories. For the paper test set, `bash scripts/reproduce.sh data/test/233.fasta` automates feature extraction, local preparation, prediction, and fusion once the checkpoints and third-party model weights are available.

```bash
python src/extract_rinalmo_spp.py data/test/233.fasta work/pred_features/BPO
python src/extract_ernierna_spp.py data/test/233.fasta work/pred_features/CCO
python src/extract_rinalmo_spp_head.py data/test/233.fasta work/pred_features/MFO
```

Each run writes DNN and homology outputs into its working directory. Combine the three aspect outputs, then apply the final per-aspect parameters:

```bash
python scripts/merge_aspect_predictions.py work/pred work/pred_all
python src/fuse_interlabelgo.py work/pred_all --champion
```

The fused output is `work/pred_all/InterLabelGO+.tsv`. Once all required assets and BLAST databases exist, the same inference/fusion sequence can be launched with `bash scripts/reproduce.sh data/test/233.fasta`; set `DINOSAUR_USE_GPU=1` to enable CUDA and `DINOSAUR_WORK`/`DINOSAUR_MODEL_DIR` to override the work/checkpoint directories. This script does not train models or run evaluation. Exact end-to-end reproduction still depends on obtaining the unpublished model checkpoints and corpora described above.

## Training

Training has additional corpus requirements beyond the files in this repository. BPO and CCO use mixed pretraining followed by ncRNA fine-tuning; their fold data and SPP features must already be present in the `DINOSAUR_MRNA_CORPUS` and `DINOSAUR_NCRNA_CORPUS` layouts expected by the configs:

```bash
python src/build_mixed_data.py
python src/train.py --config BPO --mixed
python src/train.py --config BPO --finetune --finetune-from mixed
python src/train.py --config CCO --mixed
python src/train.py --config CCO --finetune --finetune-from mixed
```

MFO uses direct training on the prepared ncRNA training set:

```bash
python src/train.py --config MFO
```

The required corpora are not included or publicly linked in this release, so these commands document the intended stages but cannot currently be reproduced from the GitHub files alone. The checked-in training entry points have not been run in this local review environment.

## Evaluation

Install `cafaeval` and evaluate the fused predictions against the matching ground-truth release with the same GO OBO and IA weights used for the reported analysis:

```bash
python scripts/evaluate_predictions.py work/pred_all/InterLabelGO+.tsv data/test/233.tsv
```

The script prepares per-aspect `pred.txt`/`gt.txt` inputs and invokes `cafaeval`. Use `--prepare-only` to inspect those inputs without running the evaluator. `cafaeval` reports unweighted Fmax (`f`) and information-content-weighted wF (`f_w`). This command follows the project's existing CAFAeval invocation and still needs an environment with `cafaeval` installed for runtime verification.

## Data and licensing

The supplied train/test sets are derived from UniProt-GOA and RNAcentral. See `data/README.md` for provenance, filtering, and applicable terms. Code is MIT licensed (see `LICENSE`); third-party weights and databases remain under their respective terms.

## Contact

Xiaohang Xue — Chengxin Zhang lab, Shenzhen Institute of Advanced Technology (SIAT), CAS.
