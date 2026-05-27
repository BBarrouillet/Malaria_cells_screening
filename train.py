"""CLI entry point: train a malaria-detection model.

Usage examples
--------------
    # Train the default model on the bundled dataset:
    python train.py --data-dir cell_images --output artifacts

    # Train a different architecture, override epochs, disable augmentation:
    python train.py --model model1 --epochs 10 --no-augment

    # Train on HSV-encoded inputs (Model 4):
    python train.py --model model4 --color-space hsv

    # Load every option from YAML and override one thing on the CLI:
    python train.py --config config.yaml --model model5 --epochs 20

Each run writes two files to ``--output``:
    {model}.keras          : the trained Keras model
    {model}_history.json   : training config, per-epoch history, test metrics
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src/`` importable when running this script directly.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "src"))

from malaria_detection.models.factory import AVAILABLE_MODELS, describe  # noqa: E402
from malaria_detection.training import train_model  # noqa: E402
from malaria_detection.utils.config import PipelineConfig, load_config  # noqa: E402
from malaria_detection.utils.logging import get_logger  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train.py",
        description="Train a malaria-detection model on a folder of cell images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file. CLI flags override values in the file.",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to dataset root (must contain train/ and test/ subfolders, "
             "each with parasitized/ and uninfected/).",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        choices=list(AVAILABLE_MODELS),
        help="Which architecture to train.",
    )
    p.add_argument("--img-size", type=int, default=None,
                   help="Square image size in pixels.")
    p.add_argument("--color-space", type=str, default=None, choices=["rgb", "hsv"],
                   help="Color space for training inputs.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--val-split", type=float, default=None,
                   help="Fraction of training data used for validation.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", type=str, default=None,
                   help="Directory to write the trained model + history JSON.")

    aug = p.add_mutually_exclusive_group()
    aug.add_argument("--augment", dest="use_augmentation", action="store_true",
                     default=None, help="Force data augmentation on.")
    aug.add_argument("--no-augment", dest="use_augmentation", action="store_false",
                     default=None, help="Disable data augmentation.")
    p.set_defaults(use_augmentation=None)

    p.add_argument("--list-models", action="store_true",
                   help="List available models and exit.")
    return p


def _apply_overrides(cfg: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    """Apply non-None CLI overrides onto a loaded config."""
    mapping = {
        "data_dir": args.data_dir,
        "img_size": args.img_size,
        "color_space": args.color_space,
        "val_split": args.val_split,
        "seed": args.seed,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "use_augmentation": args.use_augmentation,
        "output_dir": args.output,
    }
    for field_name, value in mapping.items():
        if value is not None:
            setattr(cfg, field_name, value)
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print("Available models:")
        for name in AVAILABLE_MODELS:
            print(f"  {name:<10s}  {describe(name)}")
        return 0

    log = get_logger("train")

    cfg = load_config(args.config)
    cfg = _apply_overrides(cfg, args)

    log.info("Training config: %s", cfg.to_dict())
    result = train_model(cfg)
    log.info(
        "Done. model=%s test_acc=%s test_loss=%s saved=%s",
        cfg.model,
        f"{result.test_accuracy:.4f}" if result.test_accuracy is not None else "n/a",
        f"{result.test_loss:.4f}" if result.test_loss is not None else "n/a",
        result.model_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
