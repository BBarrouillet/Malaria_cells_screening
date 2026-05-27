"""Load PNG cell images from disk into NumPy arrays.

Expected folder layout for training:

    data_dir/
        train/
            parasitized/*.png
            uninfected/*.png
        test/
            parasitized/*.png
            uninfected/*.png

For prediction-only workflows (``predict_folder``), a flat folder of PNG files
is supported — no class subfolders required.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from malaria_detection.utils.logging import get_logger

# Class index convention used throughout the pipeline:
#     0 = Uninfected, 1 = Parasitized
CLASS_NAMES: tuple[str, str] = ("uninfected", "parasitized")
CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

logger = get_logger("malaria_detection.data")

# File extensions we accept as cell images.
_SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class LoadedSplit:
    """Container for a loaded image split."""
    images: np.ndarray        # shape (N, H, W, 3), dtype float32, range [0, 1]
    labels: np.ndarray        # shape (N,), dtype int64, values in {0, 1}
    file_paths: list[Path]    # per-image paths in the same order as images/labels

    def __len__(self) -> int:
        return int(self.images.shape[0])


@dataclass(frozen=True)
class Dataset:
    """Container for a full (train, test) dataset."""
    train: LoadedSplit
    test: LoadedSplit


def _list_image_files(folder: Path) -> list[Path]:
    """Return a sorted list of supported image files directly in ``folder``."""
    files: list[Path] = []
    for entry in sorted(folder.iterdir()):
        if entry.is_file() and entry.suffix.lower() in _SUPPORTED_EXTS:
            files.append(entry)
    return files


def _read_image(path: Path, img_size: int) -> np.ndarray:
    """Read an image from disk, decode as RGB, resize, and rescale to [0, 1]."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not decode image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_image_folder(
    folder: str | Path,
    img_size: int = 64,
    label: int | None = None,
) -> LoadedSplit:
    """Load every image directly inside ``folder``.

    If ``label`` is provided, every image is assigned that label; otherwise
    labels are filled with -1 (used for unlabeled prediction-only folders).
    """
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder_path}")

    files = _list_image_files(folder_path)
    if not files:
        raise FileNotFoundError(f"No supported image files in {folder_path}")

    logger.info("Loading %d images from %s", len(files), folder_path)
    images = np.empty((len(files), img_size, img_size, 3), dtype=np.float32)
    for i, file_path in enumerate(files):
        images[i] = _read_image(file_path, img_size)

    if label is None:
        labels = np.full((len(files),), fill_value=-1, dtype=np.int64)
    else:
        labels = np.full((len(files),), fill_value=label, dtype=np.int64)

    return LoadedSplit(images=images, labels=labels, file_paths=files)


def _load_split(
    split_dir: Path,
    img_size: int,
    class_names: Iterable[str] = CLASS_NAMES,
) -> LoadedSplit:
    """Load one split (train or test) with class subfolders."""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    per_class: list[LoadedSplit] = []
    for class_name in class_names:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class subfolder not found: {class_dir} "
                f"(expected one of: {list(class_names)})"
            )
        per_class.append(
            load_image_folder(class_dir, img_size=img_size, label=CLASS_TO_INDEX[class_name])
        )

    images = np.concatenate([p.images for p in per_class], axis=0)
    labels = np.concatenate([p.labels for p in per_class], axis=0)
    files = [fp for p in per_class for fp in p.file_paths]
    return LoadedSplit(images=images, labels=labels, file_paths=files)


def load_dataset(
    data_dir: str | Path,
    img_size: int = 64,
    splits: Iterable[str] = ("train", "test"),
) -> Dataset:
    """Load the full dataset from a folder with train/test subfolders.

    ``data_dir`` is expected to contain ``train/`` and ``test/`` subdirectories,
    each with ``parasitized/`` and ``uninfected/`` class subfolders.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    splits = tuple(splits)
    if set(splits) != {"train", "test"}:
        raise ValueError(f"Expected splits=('train', 'test'); got {splits}")

    logger.info("Loading dataset from %s at %dx%d", data_path, img_size, img_size)
    train = _load_split(data_path / "train", img_size=img_size)
    test = _load_split(data_path / "test", img_size=img_size)
    logger.info(
        "Loaded %d train images, %d test images",
        len(train), len(test),
    )
    return Dataset(train=train, test=test)


def info(loaded: LoadedSplit) -> dict[str, int]:
    """Return a small summary dict for logging or sanity checks."""
    label_counts = {
        CLASS_NAMES[c]: int((loaded.labels == c).sum())
        for c in range(len(CLASS_NAMES))
    }
    return {
        "n_images": len(loaded),
        "image_shape": tuple(loaded.images.shape[1:]),
        **label_counts,
    }
