# Malaria Detection Pipeline

Deep-learning pipeline for classifying microscopy images of red blood cells as
**parasitized** (infected with *Plasmodium*) or **uninfected**. Ingests folders
of PNG cell images and either trains a new model or runs inference with a
saved one.

The flagship configuration — Model 5, a 4-block LeakyReLU CNN trained with
AdamW and geometric augmentation — reaches **98.50% test accuracy** and
**0.99 parasitized-recall** on the bundled dataset.

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── config.yaml                     # default training config
├── train.py                        # CLI: train + save a model
├── predict.py                      # CLI: score a folder of PNGs
└── src/
    └── malaria_detection/
        ├── data/                   # image loading, augmentation, HSV conversion
        ├── models/                 # 8 architectures + compile factory
        ├── training/               # train_model(), callbacks, history saving
        ├── inference/              # load saved model + predict on a folder
        ├── evaluation/             # accuracy, recall, confusion matrix
        └── utils/                  # config, logging
```

---

## Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install the package + dependencies (editable mode is nice for hacking)
pip install -e .
# or:
pip install -r requirements.txt
```

After `pip install -e .` you also get two console scripts:
`malaria-train` and `malaria-predict` (equivalent to `python train.py` /
`python predict.py`).

---

## Expected dataset layout

```
cell_images/
├── train/
│   ├── parasitized/    # *.png
│   └── uninfected/     # *.png
└── test/
    ├── parasitized/    # *.png
    └── uninfected/     # *.png
```

`predict.py` can also score a flat folder of unlabeled PNGs — that's the
typical deployment scenario.

---

## Training

The default config trains **Model 5** (4-block LeakyReLU CNN with AdamW) on
RGB 64×64 inputs with on-the-fly augmentation, for 30 epochs with
EarlyStopping + ReduceLROnPlateau.

```bash
# Train with all defaults
python train.py --data-dir cell_images --output artifacts

# Pick a different architecture
python train.py --model model1 --data-dir cell_images

# Train on HSV-encoded inputs (Model 4)
python train.py --model model4 --color-space hsv --data-dir cell_images

# Higher-resolution Model 6 (128x128)
python train.py --model model6 --img-size 128 --data-dir cell_images

# Full reproducibility from a YAML config (with a CLI override on top)
python train.py --config config.yaml --epochs 15
```

Each run writes two files to `--output`:

| File                      | Contents                                              |
|---------------------------|-------------------------------------------------------|
| `{model}.keras`           | The trained model (Keras v3 format).                  |
| `{model}_history.json`    | Per-epoch loss/accuracy + the exact training config + test metrics. |

### Available architectures

```bash
python train.py --list-models
```

| Name       | What it is                                                                   |
|------------|------------------------------------------------------------------------------|
| `base_cnn` | 2 conv blocks (32, 64), ReLU. Adam.                                          |
| `model1`   | 4 conv blocks (32→64→128→256), LeakyReLU, dropout 0.5/0.3. Adam.             |
| `model2`   | Model 1 + BatchNormalization.                                                 |
| `model3`   | Model 1 trained with augmentation.                                           |
| `model4`   | Model 3 architecture, HSV-encoded inputs.                                    |
| `model5`   | Model 3 + AdamW(lr=5e-4, wd=1e-4). 98.50% / 0.99 recall on the bundled set.    |
| `model6`   | Model 5 architecture at 128×128 input resolution.                            |
| `vgg16`    | Frozen ImageNet VGG16 + custom dense head.                                   |

---

## Inference

```bash
# Score a flat folder of new PNGs and write predictions to a CSV
python predict.py \
    --model artifacts/model5.keras \
    --images path/to/new_cells \
    --output predictions.csv

# Just print to stdout
python predict.py --model artifacts/model5.keras --images path/to/new_cells

# Score Model 4 (trained on HSV inputs)
python predict.py --model artifacts/model4.keras --images path/to/new_cells --color-space hsv

# Evaluate on a labeled holdout (folder with parasitized/ and uninfected/)
python predict.py \
    --model artifacts/model5.keras \
    --images cell_images/test \
    --eval \
    --confusion-matrix artifacts/model5_cm.png
```

The CSV columns are `file_path, predicted_class, predicted_index, confidence,
prob_uninfected, prob_parasitized`. Class index convention:
**0 = uninfected, 1 = parasitized**.

---

## Programmatic usage

```python
from malaria_detection import (
    load_dataset, get_model, train_model, predict_folder, evaluate_predictions
)
from malaria_detection.utils.config import PipelineConfig

# Train
cfg = PipelineConfig(model="model5", data_dir="cell_images", epochs=10)
result = train_model(cfg)
print("Test accuracy:", result.test_accuracy)

# Predict
rows = predict_folder("artifacts/model5.keras", "path/to/new_cells")
for r in rows[:5]:
    print(r.file_path.name, r.predicted_class, round(r.confidence, 3))
```

---

## Reproducibility notes

- `seed: 42` is set across `random`, NumPy, and TensorFlow.
- Train/validation split uses scikit-learn's `train_test_split` with a fixed
  `random_state`.
- The `ImageDataGenerator.flow` call is seeded so augmentation order is
  reproducible run-to-run.
- The `_history.json` sidecar records the exact config that produced each
  saved model — handy for keeping experiments straight on disk.

---

## License

MIT.
