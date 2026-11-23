#!/usr/bin/env bash
# Informational only: third-party checkpoints are not downloaded or redistributed here.
set -euo pipefail
cat <<'EOF'
Backbone sources used by this project:
  RiNALMo (BPO and MFO): https://huggingface.co/multimolecule/rinalmo-giga
  ERNIE-RNA (CCO):       https://github.com/Bio-HPC/ERNIE-RNA

Follow each source's installation and weight-download instructions. This script intentionally
performs no downloads because the projects have different licensing, cache, and setup requirements.
EOF
