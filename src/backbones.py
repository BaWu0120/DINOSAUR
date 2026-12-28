"""Resolve the audited backbone releases before extraction (Python 3.11)."""
import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ERNIE_REV = "aeea0c5af5f0734c4e15d974f6d95704fa2d7494"
ERNIE = {
    "pytorch_model.bin": "10de02fd6d0034cd2e6987abffb3abafad75ac0c7420697d0572c45c4fac1bfb",
    "config.json": "4fd9062bd6e2f002fb801d5bbf2aef34289bbee69edf2f9770e09307367146d7",
    "configuration_ernierna.py": "72ad38c9d4841b90a4391f58d3f71a3f5157ea285855ceed8cac0e1df1ad68ef",
    "modeling_ernierna.py": "18f47a7d8088a194c267ed1be479a66e112f4a085f5a350e898256cceafbb753",
    "tokenization_ernierna.py": "0cda9f4891310c2a1d534cb241e0f8db60077b7ff092c1990a0728403d4b46ec",
    "tokenizer_config.json": "1fd8c26aa1823ad090ace190d257e40a322444263465c7afee922c961b8f259e",
    "vocab.json": "438f3e05122c07fbbeb9e65a168904558226c72d4a6956b531a1e709f00596c4",
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
}

RINALMO_HASHES = {
    "cd93c3f21eb3e767373c9491192686b5846247bd1110693e453c1dd0f321c0db",
    # Equivalent converted checkpoint used by the original experiments.
    "e56ef0fa17fa45354f4dd0af1a0060f30206fd3c3384ea8bbd85f134d1986ca3",
}


def verify(path, allowed):
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest not in allowed:
        raise ValueError(f"Unexpected SHA-256 for {path}: {digest}. Check your cache.")


def ernie_snapshot():
    local = os.getenv("DINOSAUR_ERNIE_DIR")
    if local:
        directory = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(repo_id="Taykhoom/ERNIE-RNA",
                                           revision=ERNIE_REV, allow_patterns=list(ERNIE)))
    for name, digest in ERNIE.items():
        verify(directory / name, {digest})
    return directory


def load_ernie():
    from transformers import AutoModel, AutoTokenizer
    directory = str(ernie_snapshot())
    # The snapshot imports configuration_ernierna as a top-level module.
    sys.path.insert(0, directory)
    try:
        opts = dict(trust_remote_code=True, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(directory, **opts)
        model = AutoModel.from_pretrained(directory, output_hidden_states=True, **opts)
        return model, tok
    finally:
        sys.path.remove(directory)


def rinalmo_checkpoint():
    cache = Path.home() / ".cache" / "rinalmo_pretrained"
    path = cache / "giga-v1.pt"
    if path.exists():
        verify(path, RINALMO_HASHES)
        return path
    import gdown
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / path.name
        gdown.download(id="1-E2Ziu2VFDAgwCmQvVeAviGtsQQ94L3L", output=str(part))
        verify(part, RINALMO_HASHES)
        part.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["all", "ernie", "rinalmo"], default="all", nargs="?")
    args = parser.parse_args()
    if args.target != "rinalmo":
        print("Verified ERNIE-RNA", ernie_snapshot())
    if args.target != "ernie":
        print("Verified RiNALMo", rinalmo_checkpoint())
