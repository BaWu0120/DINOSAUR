"""Recompute DINOSAUR scores for the 422 paper targets using cached SPP and kNN inputs."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import torch
from cafaeval.evaluation import cafa_eval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from Network.model import SPPNet
from fuse_interlabelgo import CHAMPION_PARAMS, fuse_aspect_df

CONFIG = {
    "BPO": ("rinalmo_spp", 3840, 3197, "biological_process"),
    "CCO": ("spp_features_chunk", 2304, 164, "cellular_component"),
    "MFO": ("rinalmo_embeddings", 3840, 118, "molecular_function"),
}
# Acceptance criteria only. They do not enter prediction or threshold selection.
REFERENCE = {"BPO": (395, .600, .489), "CCO": (222, .851, .799), "MFO": (97, .732, .623)}


def check_files(assets):
    for line in (ROOT / "benchmark.sha256").read_text().splitlines():
        expected, name = line.split()
        external = name.endswith(".zip")
        path = (assets if external else ROOT) / name
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")
        if external:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != expected:
            raise SystemExit(f"SHA-256 mismatch: {path}")
    print("Verified both archives, test data, IA weights and GO vocabulary order.", flush=True)


@torch.inference_mode()
def predict(a, ids, data, models):
    folder, width, count, _ = CONFIG[a]
    terms = (ROOT / "data/terms" / f"{a}_terms.txt").read_text().splitlines()
    if len(terms) != count or len(set(terms)) != count:
        raise ValueError(f"Invalid vocabulary: {a}")
    arrays = [np.load(io.BytesIO(data.read(f"work/database/{folder}/{i}.npy")),
                      allow_pickle=False) for i in ids]
    x = torch.from_numpy(np.stack(arrays)).float()
    if x.shape != (422, width * 7) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid features: {a}")
    net = SPPNet(spp_levels=[1, 2, 4], aspect=a, embed_dim=width,
                 layer_list=[1024, 512], go_term_list=terms).eval()
    scores = []
    for fold in range(5):
        with models.open(f"work/models/{a}/model_{fold}.pt") as f:
            state = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        del state
        scores.append(torch.cat([net(b).sigmoid() for b in x.split(16 if a == "MFO" else 32)]).numpy())
    mean = np.mean(scores, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError(f"Non-finite predictions: {a}")
    dnn = pd.DataFrame(mean, index=ids, columns=terms).stack().reset_index()
    dnn.columns = ["EntryID", "term", "dnn_score"]
    dnn = dnn[dnn.dnn_score > .001].sort_values(["EntryID", "dnn_score"], ascending=[True, False])
    dnn = dnn.groupby("EntryID").head(500).assign(aspect=a)
    prefix = f"work/pred/{a}/"
    knn = pd.read_csv(data.open(prefix + "AlignmentKNN_RNA.tsv"), sep="\t").rename(
        columns={"Term": "term", "Aspect": "aspect", "Score": "align_score"})
    seqid = pd.read_csv(data.open(prefix + "rna_seqid.tsv"), sep="\t").rename(
        columns={"Aspect": "aspect", "MaxSeqID": "seqid"})
    fused = fuse_aspect_df(dnn, knn, seqid, a, mode="fixed", P=CHAMPION_PARAMS)
    if set(fused.EntryID) != set(ids) or fused.duplicated(["EntryID", "term"]).any():
        raise ValueError(f"Invalid fused prediction coverage: {a}")
    return fused


def evaluate(a, fused, truth, tmp, out):
    target = truth.loc[truth.aspect == a, ["EntryID", "term"]]
    folder = tmp / a
    folder.mkdir()
    gt = tmp / f"{a}.txt"
    target.to_csv(gt, sep="\t", index=False, header=False)
    fused[["EntryID", "term", "score"]].to_csv(folder / "pred.txt", sep="\t", index=False, header=False)
    frame, _ = cafa_eval(str(tmp / "go.obo"), str(folder), str(gt),
                         ia=str(ROOT / "src/IA.txt"), norm="cafa", prop="max", th_step=.01, n_cpu=1)
    curve = frame.reset_index()
    curve = curve[curve.ns == CONFIG[a][3]]
    curve.to_csv(out / f"{a}_thresholds.tsv", index=False, sep="\t")
    f = curve.loc[curve.f.idxmax()]
    w = curve.loc[curve.f_w.idxmax()]
    n = target.EntryID.nunique()
    if not (f.n == w.n == n):
        raise ValueError(f"Unexpected target count for {a}")
    return dict(aspect=a, n_eval=n, Fmax=f.f, tau_Fmax=f.tau, wFmax=w.f_w, tau_wFmax=w.tau)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--out", type=Path, default=ROOT / "work/benchmark")
    args = p.parse_args()
    check_files(args.assets)
    ids = [s[1:].split()[0] for s in (ROOT / "data/test/233.fasta").read_text(encoding="utf8").splitlines()
           if s.startswith(">")]
    truth = pd.read_csv(ROOT / "data/test/233.tsv", sep="\t")
    if len(set(ids)) != 422 or set(ids) != set(truth.EntryID):
        raise ValueError("Expected the 422 paper targets.")
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    with TemporaryDirectory() as work, ZipFile(args.assets / "models.zip") as models, \
            ZipFile(args.assets / "benchmark.zip") as data:
        tmp = Path(work)
        (tmp / "go.obo").write_bytes(data.read("third_party/go.obo"))
        for a in CONFIG:
            print(f"{a}: predicting with five checkpoints and evaluating fused scores...", flush=True)
            fused = predict(a, ids, data, models)
            fused.to_csv(args.out / f"{a}_fused.tsv", sep="\t", index=False)
            rows.append(evaluate(a, fused, truth, tmp, args.out))
    result = pd.DataFrame(rows)
    result.to_csv(args.out / "summary.tsv", sep="\t", index=False, float_format="%.10f")
    print(result.to_string(index=False))
    for r in result.itertuples():
        if (r.n_eval, round(r.Fmax, 3), round(r.wFmax, 3)) != REFERENCE[r.aspect]:
            raise SystemExit(f"Benchmark mismatch for {r.aspect}. Inspect {args.out}")
    print(f"PASS: all sample counts and six scores match at paper precision. Results: {args.out}")


if __name__ == "__main__":
    main()
