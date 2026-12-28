"""Build paper folds from the training archive or use the legacy two-corpus layout."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys


def rebuild(root):
    script = root / "rebuild_labels.py"
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    if digest != "f25c05e97605eccf18cf0fc8110b0c1e5cc4580801ddfb9ed81bb8ba46401098":
        raise ValueError("Unexpected label builder. Check the training archive version.")
    for stage, aspect in (("mixed", "BPO"), ("mixed", "CCO"),
                          ("finetune", "CCO"), ("ncRNA", "MFO")):
        for fold in range(5):
            for role in ("train", "valid"):
                split = root / "splits" / f"{aspect}_{stage}_{fold}_{role}.tsv"
                if not split.is_file():
                    raise FileNotFoundError(split)
    subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, help="Extracted training_inputs.zip root")
    args = parser.parse_args()
    if args.inputs:
        rebuild(args.inputs)
        sys.exit(0)


# Strategy 2: build the (mRNA+ncRNA) mixed data directory Data/mixed/
# Merge fold data from trans_RNAFM (mRNA) and trans_RNAFM_finetune_mrna (ncRNA)
# source mask: True=ncRNA, False=mRNA (for InterlabelGODataset.is_ncrna / loss weighting)
import os as _os, sys as _sys
_root = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_root, 'paths.py')) and _os.path.dirname(_root) != _root:
    _root = _os.path.dirname(_root)
_sys.path.insert(0, _root)
import paths  # noqa: E402  (all paths live in paths.py; override with $DINOSAUR_ROOT)
import os, shutil
import numpy as np
import scipy.sparse as ssp

ASPECTS = ['BPO', 'CCO', 'MFO']
FOLDS = 5

MRNA_DIR = str(paths.MRNA_CORPUS)
NCRNA_DIR = str(paths.NCRNA_CORPUS)
OUT_DIR = str(paths.WORK / 'Data' / 'mixed')

os.makedirs(OUT_DIR, exist_ok=True)

def merge_split(mrna_dir, ncrna_dir, out_dir, a, split):
    mr_npy = os.path.join(mrna_dir, f'{a}_{split}_names.npy')
    nc_npy = os.path.join(ncrna_dir, f'{a}_{split}_names.npy')
    if not (os.path.exists(mr_npy) and os.path.exists(nc_npy)):
        return 0
    mr_names = np.load(mr_npy, allow_pickle=True)
    nc_names = np.load(nc_npy, allow_pickle=True)
    if mr_names.ndim == 0:
        mr_names = np.array([mr_names.item()])
    if nc_names.ndim == 0:
        nc_names = np.array([nc_names.item()])

    mr_labels = ssp.load_npz(os.path.join(mrna_dir, f'{a}_{split}_labels.npz'))
    nc_labels = ssp.load_npz(os.path.join(ncrna_dir, f'{a}_{split}_labels.npz'))
    assert mr_labels.shape[1] == nc_labels.shape[1], f"{a} {split} column count mismatch"

    names = np.concatenate([mr_names, nc_names])
    labels = ssp.vstack([mr_labels, nc_labels]).tocsr()
    source = np.concatenate([np.zeros(len(mr_names), dtype=bool),
                             np.ones(len(nc_names), dtype=bool)])

    np.save(os.path.join(out_dir, f'{a}_{split}_names.npy'), names)
    ssp.save_npz(os.path.join(out_dir, f'{a}_{split}_labels.npz'), labels)
    np.save(os.path.join(out_dir, f'{a}_{split}_source.npy'), source)
    return len(names)

for i in range(FOLDS):
    for a in ASPECTS:
        mfold = os.path.join(MRNA_DIR, f'fold_{i}', a)
        nfold = os.path.join(NCRNA_DIR, f'fold_{i}', a)
        out = os.path.join(OUT_DIR, f'fold_{i}', a)
        os.makedirs(out, exist_ok=True)
        nt = merge_split(mfold, nfold, out, a, 'train')
        nv = merge_split(mfold, nfold, out, a, 'valid')
        print(f'fold_{i}/{a}: train={nt}, valid={nv}')

# terms are identical; copy from the ncRNA top level to the aspect top level
for a in ASPECTS:
    os.makedirs(os.path.join(OUT_DIR, a), exist_ok=True)
    shutil.copy(os.path.join(NCRNA_DIR, a, f'{a}_terms.txt'),
                os.path.join(OUT_DIR, a, f'{a}_terms.txt'))

print(f'\n✅ mixed data built: {OUT_DIR}')
