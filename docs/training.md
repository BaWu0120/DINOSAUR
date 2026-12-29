# Train DINOSAUR from RNA sequences

Train five classification heads per GO aspect using frozen language models. Download [training_inputs.zip](https://ndownloader.figshare.com/files/73112908) from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2) into the repository root or use the command below. See [prediction and evaluation](prediction.md) for the separate BLAST+ and CAFA steps. The input mRNA corpus uses a vocabulary informed by the historical unique_225 release. The label builder reads the supplied training annotations and splits and excludes test/233.tsv.

## Run on Linux

Follow the [GPU extraction setup](extraction.md) including both backbones. Activate that environment and start from the repository root. Use a new run directory for each experiment. Extraction reuses existing vectors and training writes checkpoints to the supplied output path.

```bash
python -m pip install scipy==1.11.4 pandas==2.1.4 obonet==1.0.0 networkx==3.2.1
# Skip the download if the archive is already in the repository root.
curl -fL https://ndownloader.figshare.com/files/73112908 -o training_inputs.zip
(
  set -e
  echo '6c017b9d6de4f1ff3380cc3938ef4dec1951b48082ea92b6530c8d44537bd638  training_inputs.zip' | sha256sum -c -
  python -m zipfile -e training_inputs.zip work/training_inputs
  bash scripts/train_paper.sh work/training_inputs work/paper-training
)
```

## Run individual stages

The wrapper first runs `python src/build_mixed_data.py --inputs work/training_inputs` to invoke the archive's label builder for all four stages. BP and CC use pooled features from both training FASTAs. MF uses only ncRNA with head truncation and offline pooling. After extraction, run the following commands. Add `--fold 0 --epochs 1` to each for a short check in a separate run directory.

```bash
args=(--inputs work/training_inputs --features work/paper-training/features --output work/paper-training/models)
python src/train.py --config BPO "${args[@]}"
python src/train.py --config CCO "${args[@]}"
python src/train.py --config CCO --finetune "${args[@]}"
python src/train.py --config MFO "${args[@]}"
```

| Stage | Model folder under output | IA in the loss |
|---|---|---|
| BP mixed | mixed/BPO | mRNA for soft-F1 |
| CC mixed | mixed/CCO | mRNA for soft-F1 |
| CC ncRNA fine-tuning | finetune/CCO | mRNA for soft-F1 |
| MF ncRNA | ncRNA/MFO | Unweighted training. Validation uses ncRNA weights only for soft-F1. |

CC fine-tuning loads the matching mixed fold. MF uses dropout 0.3, mean BCE, AMSGrad and a validation-loss scheduler. Final benchmark evaluation uses ncRNA IA for every aspect. The CPU benchmark reads archived checkpoints separately.

## Predict with newly trained heads

Use the same GO release as training. For example, in a clean checkout, after extracting features for a query FASTA using the [extraction guide](extraction.md), run the DNN branch without alignment:

```bash
mkdir -p third_party
cp -n work/training_inputs/ontology/go.obo third_party/go.obo
cmp work/training_inputs/ontology/go.obo third_party/go.obo
python src/predict.py --config CCO --no_align -f query.fasta -w work/query/CCO \
  --model_dir work/paper-training/models --feature_dir work/query-features/CCO
```

The model root selects mixed/BPO, finetune/CCO and ncRNA/MFO. Checkpoints now include a sibling term-order file. Earlier staged models use the matching bundled vocabulary. A flat model root with BPO, CCO and MFO subfolders is also supported. Each run averages the available folds. A one-fold check does not reproduce the five-fold ensemble. Use a fresh ontology cache when changing GO versions. The separate alignment workflow in scripts/reproduce.sh accepts this root via DINOSAUR_MODEL_DIR and also requires BLAST+ and reference data.

## Reproduction notes

- Always specify --inputs. Legacy paths assume a different directory layout. Use the original archive with the included IA files. Their hashes are checked after converting CRLF to LF.
- As in the original BP and CC runs, the trainer uses the five-epoch EarlyStop default and tracks validation Fmax when monitor is set to both. The legacy min_epochs field of 15 is unused for these two aspects. MF uses 15 and monitors validation loss.
- The MF training wrapper extracts features in batches of 8 to match the original setting. The separate extraction example uses 16. MF data loading uses zero worker processes here instead of up to two in the original runs. Pinned memory is requested on all devices.
- A clean GPU environment produced pooled features from a small FASTA subset and trained each stage for one batch with one validation batch. This does not validate full five-fold retraining or the combined wrapper. Feature extraction can vary slightly across environments.
