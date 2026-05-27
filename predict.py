"""CLI entry point: run inference with a saved model on a folder of PNGs.

Usage examples
--------------
    # Predict on every PNG in a flat folder, write a CSV with the results:
    python predict.py --model artifacts/model5.keras --images path/to/pngs/ --output preds.csv

    # Print to stdout instead of writing a CSV:
    python predict.py --model artifacts/model5.keras --images path/to/pngs/

    # If the saved model was trained on HSV inputs (Model 4), pass --color-space hsv:
    python predict.py --model artifacts/model4.keras --images path/to/pngs/ --color-space hsv

    # Optional: if you have a labeled test folder (parasitized/, uninfected/)
    # rather than a flat folder, pass --eval to get accuracy/recall/confusion matrix.
    python predict.py --model artifacts/model5.keras --images cell_images/test --eval
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Make ``src/`` importable when running this script directly.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "src"))

from malaria_detection.data.loader import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_INDEX,
    _list_image_files,
    load_image_folder,
)
from malaria_detection.data.preprocessing import rgb_to_hsv  # noqa: E402
from malaria_detection.evaluation import (  # noqa: E402
    evaluate_predictions,
    save_confusion_matrix_plot,
)
from malaria_detection.inference import (  # noqa: E402
    load_saved_model,
    predict_folder,
    predict_images,
)
from malaria_detection.inference.predictor import _input_image_size  # noqa: E402
from malaria_detection.utils.logging import get_logger  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="predict.py",
        description="Run inference with a saved malaria-detection model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", type=str, required=True,
                   help="Path to a saved Keras model (.keras or .h5).")
    p.add_argument("--images", type=str, required=True,
                   help="Folder of PNG images to score. "
                        "Flat folder for inference; "
                        "with parasitized/ and uninfected/ subfolders if --eval.")
    p.add_argument("--output", type=str, default=None,
                   help="Write a CSV with one row per image. Stdout if omitted.")
    p.add_argument("--color-space", type=str, default="rgb", choices=["rgb", "hsv"],
                   help="Color space the model expects (use hsv for Model 4).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval", dest="run_eval", action="store_true",
                   help="Treat --images as a labeled folder with parasitized/ "
                        "and uninfected/ subdirectories and report metrics.")
    p.add_argument("--confusion-matrix", type=str, default=None,
                   help="If --eval is set, save a confusion-matrix PNG to this path.")
    return p


def _write_csv(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["file_path", "predicted_class", "predicted_index", "confidence",
             *(f"prob_{c}" for c in CLASS_NAMES)]
        )
        for r in rows:
            writer.writerow([
                str(r.file_path),
                r.predicted_class,
                r.predicted_index,
                f"{r.confidence:.6f}",
                *[f"{r.probabilities[c]:.6f}" for c in CLASS_NAMES],
            ])


def _print_rows(rows) -> None:
    for r in rows:
        print(
            f"{r.file_path}\t{r.predicted_class}\t"
            f"conf={r.confidence:.4f}\t"
            + "\t".join(f"{c}={r.probabilities[c]:.4f}" for c in CLASS_NAMES)
        )


def _predict_eval(args: argparse.Namespace, log) -> list:
    """Predict over a labeled folder (parasitized/, uninfected/) and report metrics."""
    images_dir = Path(args.images)
    model = load_saved_model(args.model)
    img_size = _input_image_size(model)

    # Load each class subfolder so we know the ground-truth labels.
    rows = []
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []

    for class_name in CLASS_NAMES:
        class_dir = images_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"--eval expects {class_dir} to exist (a folder named after "
                f"each class: {list(CLASS_NAMES)})"
            )

    for class_name in CLASS_NAMES:
        class_dir = images_dir / class_name
        loaded = load_image_folder(class_dir, img_size=img_size, label=CLASS_TO_INDEX[class_name])
        log.info("Scoring %d images in class '%s'", len(loaded), class_name)
        preds = predict_images(
            model,
            images=loaded.images,
            file_paths=loaded.file_paths,
            color_space=args.color_space,
            batch_size=args.batch_size,
        )
        rows.extend(preds)
        for pred in preds:
            y_true.append(CLASS_TO_INDEX[class_name])
            y_pred.append(pred.predicted_index)
            confidences.append(pred.confidence)

    report = evaluate_predictions(y_true, y_pred)

    print("\n=== Evaluation ===")
    print(f"Accuracy: {report.accuracy * 100:.2f}%")
    print(f"Confusion matrix (rows = actual, cols = predicted):")
    print(f"             {'  '.join(c[:12].ljust(12) for c in CLASS_NAMES)}")
    for i, row in enumerate(report.confusion_matrix):
        print(f"  {CLASS_NAMES[i]:<12s} "
              + "  ".join(f"{v:<12d}" for v in row))
    print("\nPer-class metrics:")
    for class_name in CLASS_NAMES:
        cls_metrics = report.classification_report[class_name]
        print(
            f"  {class_name:<12s} precision={cls_metrics['precision']:.4f} "
            f"recall={cls_metrics['recall']:.4f} f1={cls_metrics['f1-score']:.4f} "
            f"support={int(cls_metrics['support'])}"
        )

    if args.confusion_matrix:
        out = save_confusion_matrix_plot(report, args.confusion_matrix,
                                         title=f"Confusion Matrix — {Path(args.model).stem}")
        log.info("Wrote confusion matrix plot to %s", out)

    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = get_logger("predict")

    images_path = Path(args.images)
    if not images_path.is_dir():
        log.error("--images path is not a directory: %s", images_path)
        return 2

    if args.run_eval:
        rows = _predict_eval(args, log)
    else:
        # Flat folder of PNGs — let the high-level helper handle loading.
        # Quick sanity check so a user pointing at the dataset root gets a helpful error.
        if not _list_image_files(images_path):
            log.error(
                "No PNG/JPG files directly in %s. "
                "If you have a labeled folder with parasitized/ and uninfected/ "
                "subfolders, pass --eval.",
                images_path,
            )
            return 2
        rows = predict_folder(
            model_path=args.model,
            images_dir=images_path,
            color_space=args.color_space,
            batch_size=args.batch_size,
        )

    if args.output:
        _write_csv(rows, Path(args.output))
        log.info("Wrote %d rows to %s", len(rows), args.output)
    elif not args.run_eval:
        _print_rows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
