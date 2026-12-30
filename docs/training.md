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

Follow [prediction and evaluation](prediction.md) with `DINOSAUR_MODEL_DIR="$PWD/work/paper-training/models"`. The prediction script selects the BP mixed, CC fine-tuned and MF ncRNA checkpoints. It averages all available folds, so check that each final directory contains `model_0.pt` through `model_4.pt` and retain the term-order files.

## Reproducibility

- Use the IA files and fold assignments in the training archive. The training script checks IA hashes after normalizing line endings.
- BP and CC track validation Fmax with the five-epoch EarlyStop default. MF monitors validation loss with a patience of 15 epochs.
- The training wrapper extracts MF features in batches of eight. Variations in GPU arithmetic, batch size and optimization can change individual predictions.
- A full Linux run completed all 20 training tasks across four stages and generated 15 final classifiers. On the 422 test RNAs, all six Fmax and weighted Fmax values differed by less than 1% relative to the published scores in that run. This is an observed result for one run.
