"""Console-script entry points exposed via ``pip install``.

After installing the package (``pip install -e .``) you can run:

    malaria-train --help
    malaria-predict --help

These are thin wrappers around ``train.py`` and ``predict.py`` at the repo
root so installable usage and "python train.py ..." usage stay in sync.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_script_module(name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _repo_root() -> Path:
    """Locate the repo root that holds ``train.py`` / ``predict.py``."""
    here = Path(__file__).resolve()
    # When installed from source: <repo_root>/src/malaria_detection/cli.py
    # So the repo root is three levels up.
    return here.parents[2]


def _train_entry() -> int:
    train = _load_script_module("_malaria_train_cli", _repo_root() / "train.py")
    return int(train.main(sys.argv[1:]) or 0)


def _predict_entry() -> int:
    predict = _load_script_module("_malaria_predict_cli", _repo_root() / "predict.py")
    return int(predict.main(sys.argv[1:]) or 0)
