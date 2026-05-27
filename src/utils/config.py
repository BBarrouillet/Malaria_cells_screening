"""Configuration loading and dataclasses.

Configuration values are layered:
    1. Built-in defaults (see ``DEFAULT_CONFIG``).
    2. A YAML file passed via ``--config``.
    3. CLI overrides (handled by the calling script).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    # Data
    "data_dir": "cell_images",
    "img_size": 64,
    "color_space": "rgb",      # "rgb" or "hsv"
    "val_split": 0.2,
    "seed": 42,

    # Model
    "model": "model5",

    # Training
    "epochs": 30,
    "batch_size": 64,
    "use_augmentation": True,
    "augmentation": {
        "rotation_range": 40,
        "width_shift_range": 0.2,
        "height_shift_range": 0.2,
        "horizontal_flip": True,
        "vertical_flip": True,
        "zoom_range": 0.2,
        "fill_mode": "nearest",
    },

    # Callbacks
    "early_stopping_patience": 5,
    "reduce_lr_factor": 0.2,
    "reduce_lr_patience": 3,
    "min_lr": 1e-6,

    # Output
    "output_dir": "artifacts",
}


@dataclass
class PipelineConfig:
    """Strongly-typed view of the pipeline config.

    Use ``from_dict`` to load from a nested dict (typically YAML).
    """
    data_dir: str = DEFAULT_CONFIG["data_dir"]
    img_size: int = DEFAULT_CONFIG["img_size"]
    color_space: str = DEFAULT_CONFIG["color_space"]
    val_split: float = DEFAULT_CONFIG["val_split"]
    seed: int = DEFAULT_CONFIG["seed"]

    model: str = DEFAULT_CONFIG["model"]

    epochs: int = DEFAULT_CONFIG["epochs"]
    batch_size: int = DEFAULT_CONFIG["batch_size"]
    use_augmentation: bool = DEFAULT_CONFIG["use_augmentation"]
    augmentation: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CONFIG["augmentation"]))

    early_stopping_patience: int = DEFAULT_CONFIG["early_stopping_patience"]
    reduce_lr_factor: float = DEFAULT_CONFIG["reduce_lr_factor"]
    reduce_lr_patience: int = DEFAULT_CONFIG["reduce_lr_patience"]
    min_lr: float = DEFAULT_CONFIG["min_lr"]

    output_dir: str = DEFAULT_CONFIG["output_dir"]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        merged = {**DEFAULT_CONFIG, **(data or {})}
        if "augmentation" in (data or {}):
            merged["augmentation"] = {
                **DEFAULT_CONFIG["augmentation"],
                **(data["augmentation"] or {}),
            }
        valid_keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in merged.items() if k in valid_keys})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None) -> PipelineConfig:
    """Load a YAML config file or return defaults if ``path`` is None."""
    if path is None:
        return PipelineConfig()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r") as f:
        data = yaml.safe_load(f) or {}
    return PipelineConfig.from_dict(data)
