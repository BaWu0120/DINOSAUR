"""Load one aspect configuration for the legacy training/prediction modules.

Select a config with ``--config BPO|CCO|MFO`` or DINOSAUR_CONFIG.  The config
argument is also read before argparse runs because existing modules use
settings at import time.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


def _selected_config() -> str:
    value = os.environ.get("DINOSAUR_CONFIG")
    if value:
        return value.upper()
    args = sys.argv[1:]
    for index, arg in enumerate(args):
        if arg == "--config" and index + 1 < len(args):
            return args[index + 1].upper()
        if arg.startswith("--config="):
            return arg.split("=", 1)[1].upper()
    return "BPO"


_name = _selected_config()
if _name not in {"BPO", "CCO", "MFO"}:
    raise RuntimeError("Choose a configuration with --config BPO|CCO|MFO or DINOSAUR_CONFIG.")

_root = Path(__file__).resolve().parents[1]
_config_path = _root / "configs" / f"{_name}.py"
_spec = importlib.util.spec_from_file_location(f"dinosaur_config_{_name}", _config_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load DINOSAUR config: {_config_path}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

for _key in ("settings_dict", "training_config", "mixed_config", "finetune_config", "SPP_LEVELS"):
    if hasattr(_module, _key):
        globals()[_key] = getattr(_module, _key)
mixed_config = globals().get("mixed_config", {"loss_strategy": "zlpr"})
finetune_config = globals().get("finetune_config", {})
ASPECTS = [_name]
CONFIG_NAME = _name
