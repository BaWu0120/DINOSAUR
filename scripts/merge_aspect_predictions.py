#!/usr/bin/env python3
"""Merge per-aspect prediction files into the layout expected by fusion."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pred_root", type=Path,
                        help="directory containing BPO/, CCO/, and MFO/ prediction folders")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = ("InterLabelGO.tsv", "AlignmentKNN_RNA.tsv", "rna_seqid.tsv")
    for filename in files:
        frames = []
        for aspect in ("BPO", "CCO", "MFO"):
            path = args.pred_root / aspect / filename
            if not path.is_file():
                raise SystemExit(f"Missing prediction input: {path}")
            frames.append(pd.read_csv(path, sep="\t"))
        pd.concat(frames, ignore_index=True).to_csv(
            args.out_dir / filename, sep="\t", index=False
        )
        print(f"Merged {filename} -> {args.out_dir / filename}")


if __name__ == "__main__":
    main()
