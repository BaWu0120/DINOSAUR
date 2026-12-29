#!/usr/bin/env python3
"""Prepare per-aspect CAFAeval inputs and optionally run cafaeval."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

import pandas as pd


ASPECTS = ("BPO", "CCO", "MFO")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="fused TSV with EntryID, aspect, term, score columns")
    parser.add_argument("ground_truth", type=Path, help="reference TSV with EntryID, aspect, term columns")
    parser.add_argument("--obo", type=Path, default=Path("third_party/go.obo"))
    parser.add_argument("--ia", type=Path, default=Path("src/IA.txt"))
    parser.add_argument("--out", type=Path, default=Path("eval"))
    parser.add_argument("--prepare-only", action="store_true", help="write CAFAeval inputs but do not call cafaeval")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cafaeval", default="cafaeval", help="cafaeval executable")
    args = parser.parse_args()

    pred = pd.read_csv(args.predictions, sep="\t")
    truth = pd.read_csv(args.ground_truth, sep="\t")
    pred_required = {"EntryID", "aspect", "term", "score"}
    truth_required = {"EntryID", "aspect", "term"}
    if not pred_required.issubset(pred.columns):
        raise SystemExit(f"Prediction TSV must contain columns: {sorted(pred_required)}")
    if not truth_required.issubset(truth.columns):
        raise SystemExit(f"Ground-truth TSV must contain columns: {sorted(truth_required)}")

    for aspect in ASPECTS:
        out_dir = args.out / aspect
        out_dir.mkdir(parents=True, exist_ok=True)
        g = truth.loc[truth["aspect"] == aspect, ["EntryID", "term"]].drop_duplicates()
        ids = set(g["EntryID"])
        p = pred.loc[(pred["aspect"] == aspect) & pred["EntryID"].isin(ids),
                     ["EntryID", "term", "score"]]
        p = p.sort_values("score", ascending=False).drop_duplicates(["EntryID", "term"])
        pred_dir = out_dir / "predictions"
        pred_dir.mkdir(exist_ok=True)
        p.to_csv(pred_dir / "pred.txt", sep="\t", index=False, header=False)
        g.to_csv(out_dir / "gt.txt", sep="\t", index=False, header=False)
        print(f"{aspect}: {len(ids)} annotated entries, {len(g)} reference terms, {len(p)} predictions")

        if not args.prepare_only:
            if not args.obo.is_file():
                raise SystemExit(f"GO ontology file not found: {args.obo}")
            if not args.ia.is_file():
                raise SystemExit(f"IA weights not found: {args.ia}")
            if shutil.which(args.cafaeval) is None and not Path(args.cafaeval).is_file():
                raise SystemExit(f"cafaeval executable not found: {args.cafaeval}")
            cmd = [args.cafaeval, str(args.obo), str(pred_dir), str(out_dir / "gt.txt"),
                   "-out_dir", str(out_dir / "output"), "-threads", str(args.threads), "-ia", str(args.ia)]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
