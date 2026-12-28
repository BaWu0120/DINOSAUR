"""Repeat extraction from an existing audit and compare all three outputs."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "BPO": ("extract_rinalmo_spp.py", "--batch", "8"),
    "CCO": ("extract_ernierna_spp.py", "--batch", "32", "--group", "64"),
    "MFO": ("extract_rinalmo_spp_head.py", "--batch", "16"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path, help="New directory. Existing paths are refused.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    failed = []
    for aspect, (script, *opts) in SCRIPTS.items():
        fasta = args.audit / "work_inputs" / f"samples_{aspect}.fasta"
        ref = args.audit / "new_features" / f"{aspect}_github_extract"
        fresh = args.output / aspect
        if not fasta.is_file() or not ref.is_dir():
            raise FileNotFoundError(f"Missing audit inputs for {aspect}")
        subprocess.run([sys.executable, ROOT / "src" / script, fasta, fresh, *opts], check=True)
        with (args.output / f"{aspect}.tsv").open("wb") as out:
            result = subprocess.run([sys.executable, ROOT / "scripts/check_features.py",
                                     aspect, fasta, ref, fresh], stdout=out)
        if result.returncode:
            failed.append(aspect)
    if failed:
        raise SystemExit(f"Check comparison files and logs for {failed}")


if __name__ == "__main__":
    main()
