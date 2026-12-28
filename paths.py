"""
Single place for every path used by the released scripts.
Override the repository root/work directory with DINOSAUR_ROOT and DINOSAUR_WORK if needed.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DINOSAUR_ROOT", Path(__file__).resolve().parent)).resolve()

DATA           = ROOT / "data"
DATA_TRAIN     = DATA / "train"          # 219.fasta / 219.tsv        (shipped)
DATA_TEST      = DATA / "test"           # 233.fasta / 233.tsv        (shipped)

SRC            = ROOT / "src"
WORK           = Path(os.environ.get("DINOSAUR_WORK", ROOT / "work")).resolve()
MODELS         = WORK / "models"         # checkpoints and training artifacts
THIRD_PARTY    = ROOT / "third_party"    # go.obo and external corpora. See docs/extraction.md for caches.

# --- transfer-learning corpora (external, not included in the benchmark) -----
# Expected layout:  corpora/ncrna/  and  corpora/mrna/   (fold splits + sparse label matrices)
CORPORA        = Path(os.environ.get("DINOSAUR_CORPORA", ROOT / "third_party/corpora"))
NCRNA_CORPUS   = Path(os.environ.get("DINOSAUR_NCRNA_CORPUS", CORPORA / "ncrna"))
# The coding (mRNA) side comes from the companion mRNA->ncRNA transfer study.
# Skipping it means skipping pre-training — that is the `without transfer`
# configuration we report in the paper's ablation.
MRNA_CORPUS    = Path(os.environ.get("DINOSAUR_MRNA_CORPUS", CORPORA / "mrna"))

ALIGNMENT_DB   = WORK / "alignment_database"   # built by src/rna_prepare_data.py --make_db
ALIGNMENT_LABELS = WORK / "alignment_labels"
BLAST_BIN      = os.environ.get("DINOSAUR_BLAST_BIN", "")   # "" = use blastn from PATH
