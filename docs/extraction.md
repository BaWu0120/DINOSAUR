# Extract classifier inputs from RNA FASTA

Use a separate Linux environment for extraction. The CPU benchmark uses different versions and already contains pooled inputs. The server audit used Python 3.11, a CUDA 12.1 PyTorch build and NVIDIA GPUs. Use trusted model sources only. ERNIE-RNA runs third-party Python code from a pinned snapshot. The loader checks eight files against SHA-256 digests before loading.

## Setup

Run from the repository root. If python3.11 is not on PATH, use its absolute path when creating the environment. Install a matching CUDA toolkit for building FlashAttention if a compatible wheel is unavailable.

```bash
python3.11 -m venv .venv-extract
source .venv-extract/bin/activate
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-extraction.txt
# BP and MF only
python -m pip install flash-attn==2.3.6 --no-build-isolation
python -m pip install --no-deps git+https://github.com/lbcb-sci/RiNALMo.git@2c2c5c14a5ae609d8c560a5d9ca32e51e0288955
bash scripts/download_backbones.sh all
```

The download script accepts `ernie`, `rinalmo` or `all`. For CC alone, skip both BP/MF installs and use `ernie`. To reuse a local [ERNIE-RNA snapshot](https://huggingface.co/Taykhoom/ERNIE-RNA/tree/aeea0c5af5f0734c4e15d974f6d95704fa2d7494), set `DINOSAUR_ERNIE_DIR` to its directory. No model-specific PYTHONPATH is needed. RiNALMo uses the official giga-v1.pt in ~/.cache/rinalmo_pretrained/. Existing weights must match the official or audited converted file.

## Extract

Use a fresh output directory per input dataset and model. Existing IDs are skipped, so never reuse a directory for changed sequences. Use unique, filename-safe FASTA IDs.

```bash
python src/extract_rinalmo_spp.py data/test/233.fasta work/features/BPO --batch 8
python src/extract_ernierna_spp.py data/test/233.fasta work/features/CCO --batch 32 --group 64
python src/extract_rinalmo_spp_head.py data/test/233.fasta work/features/MFO --batch 16
```

| Aspect | Input handling | Output per record |
|---|---|---|
| BP | RiNALMo, uniform chunks up to 1020 nt | 26880 |
| CC | ERNIE-RNA, uniform chunks up to 1022 nt | 16128 |
| MF | RiNALMo, first 1020 nt | 26880 |

All three scripts produce one pooled float32 vector per RNA. For MF the original pipeline stored per-base embeddings and pooled inside the model. Use the exported vector directly with SPPNet. Do not pool twice.

The original audit sampled 24 records per aspect including training records. The largest observed absolute changes in five-fold mean DNN scores relative to historical inputs were approximately 0.000357 (BP), 0.0000021 (CC) and 0.000396 (MF). Some BP and MF scores crossed thresholds. These observations do not bound the error on the complete dataset. For the published scores use the archived benchmark inputs. The scripts/reproduce.sh workflow now defers DNN parent propagation until evaluation of fused scores. See [prediction and evaluation](prediction.md) for the tested stages, dependencies and limitations.

## Validation scope

On a Linux GPU host, a clean Python 3.11 environment downloaded both backbones into empty caches and verified their hashes. CC ran without a custom PYTHONPATH. All 72 pooled vectors (24 per aspect) matched the previous extraction audit exactly. Five-fold mean DNN scores also matched the previous audit with all 15 checkpoints. The comparison to historical experiment inputs above is a separate test.

The extraction environment covers feature generation and comparison only. The development prediction workflow also needs the relevant packages in requirements.txt, GO data, BLAST+, databases and checkpoints. Evaluation requires CAFA-evaluator. See [workflow status](legacy-preview.md).

## Regression check

Compare two independent extractions of the same FASTA. Use pooled reference vectors, including for MF. The command reports errors per record and exits with status 1 if any vector falls outside the selected tolerance.

```bash
python scripts/check_features.py CCO sample.fasta reference/CCO fresh/CCO > cc.tsv
```
