"""Compare a fresh extraction against an existing directory of pooled vectors."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from Bio import SeqIO


def compare(aspect, fasta, reference, candidate, rtol, atol):
    if reference.resolve() == candidate.resolve():
        raise ValueError("Use independent reference and candidate directories.")
    width = 16128 if aspect == "CCO" else 26880
    ids = [record.id for record in SeqIO.parse(fasta, "fasta")]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty FASTA with unique IDs.")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["aspect", "id", "max_abs", "relative_l2", "exact", "allclose"])
    failures = 0
    for key in ids:
        paths = [directory / (key + ".npy") for directory in (reference, candidate)]
        if any(p.name != key + ".npy" for p in paths):
            raise ValueError("Expected filename-safe IDs.")
        if paths[0].samefile(paths[1]):
            raise ValueError(f"Identical input paths for {key}")
        arrays = [np.load(p, allow_pickle=False) for p in paths]
        for x in arrays:
            if x.shape != (width,) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"Invalid {aspect} vector for {key}: {x.shape}, {x.dtype}")
        ref, new = (x.astype(np.float64) for x in arrays)
        diff = new - ref
        relative = np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-30)
        close = np.allclose(new, ref, rtol=rtol, atol=atol)
        failures += int(not close)
        writer.writerow([aspect, key, abs(diff).max(), relative, np.array_equal(new, ref), close])
    print(f"{failures}/{len(ids)} outside rtol={rtol}, atol={atol}", file=sys.stderr)
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aspect", choices=["BPO", "CCO", "MFO"])
    for field in ("fasta", "reference", "candidate"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-6)
    sys.exit(compare(**vars(parser.parse_args())))
