# Workflow status and November preview

Use the [CPU benchmark](../README.md) for the 422 test records. The [Figshare archives](https://doi.org/10.6084/m9.figshare.35494450) provide 15 checkpoints and cached test inputs. The current wFmax values are 0.489 for BP, 0.799 for CC and 0.623 for MF. The benchmark applies max propagation to fused predictions at evaluation.

For new FASTA inputs, follow the [feature extraction guide](extraction.md). Running scripts/reproduce.sh additionally requires model files in the configured layout, GO data, BLAST+ and the prediction dependencies. See [prediction and evaluation](prediction.md) for the five-query test and remaining limitations.

## Retraining prerequisites

The repository includes ncRNA training and test FASTA and GO annotation files. Reproducing training also requires the original fold assignments, label matrices or their reconstruction, training weights and the mRNA corpus for BP and CC. Get [training_inputs.zip](https://ndownloader.figshare.com/files/73112908) from [Figshare v2](https://doi.org/10.6084/m9.figshare.35494450.v2) and follow the [training guide](training.md). Full retraining has not yet been validated.

## Historical instructions

The [archived November source preview](https://github.com/BaWu0120/DINOSAUR/blob/2ef97fef5e812b348964562758b617ac3d537979/docs/legacy-preview.md) preserves the earlier development commands. Its model availability notes, MF score and pre-fusion propagation settings are obsolete.
