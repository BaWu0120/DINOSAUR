# Train DINOSAUR from RNA sequences

This validation workflow trains five classification heads per GO aspect using frozen language models. Use the separate candidate archive training_inputs.zip (SHA-256 `6c017b9d6de4f1ff3380cc3938ef4dec1951b48082ea92b6530c8d44537bd638`). The benchmark deposit does not contain this archive. The input mRNA corpus uses a vocabulary informed by the historical unique_225 release. The label builder reads the supplied training annotations and splits and excludes test/233.tsv.

## Run on Linux

Follow the [GPU extraction setup](extraction.md) including both backbones. Activate that environment and start from the repository root. Use a new run directory for each experiment. Extraction reuses existing vectors and training writes checkpoints to the supplied output path.

```bash
python -m pip install scipy==1.11.4 pandas==2.1.4 obonet==1.0.0 networkx==3.2.1
unzip training_inputs.zip -d work/training_inputs
bash scripts/train_paper.sh work/training_inputs work/paper-training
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

Small CPU runs using previously extracted vectors checked training and checkpoint reload for one batch per stage. Full five-fold GPU retraining from FASTA and the combined wrapper still need validation. Feature extraction can vary slightly across environments.
