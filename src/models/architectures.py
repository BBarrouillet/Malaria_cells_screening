"""Model architectures.

Eight CNN variants for parasitized / uninfected red-blood-cell classification:

    - base_cnn:  2 conv blocks, ReLU                  (baseline)
    - model1:    4 conv blocks, LeakyReLU             (deeper)
    - model2:    Model 1 + BatchNormalization
    - model3:    Model 1 architecture (trained with augmentation)
    - model4:    Model 3 architecture on HSV inputs
    - vgg16:     Frozen ImageNet VGG16 + dense head    (transfer learning)
    - model5:    Model 3 + AdamW optimizer
    - model6:    Model 5 at 128x128 input resolution

Every model outputs a softmax over 2 classes:
    index 0 = uninfected, index 1 = parasitized.

These functions return *uncompiled* Keras models. The factory in
``factory.py`` is responsible for compiling each architecture with the right
optimizer / loss / metrics.
"""

from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    LeakyReLU,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential

NUM_CLASSES = 2


def _default_shape(input_shape: tuple[int, int, int] | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(input_shape) if input_shape else fallback


def build_base_cnn(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Baseline: 2 conv blocks with ReLU."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=shape),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="base_cnn",
    )


def _build_4block_leakyrelu(
    input_shape: tuple[int, int, int],
    use_batch_norm: bool = False,
    name: str = "model1",
) -> Model:
    """Internal: build the shared 4-conv-block LeakyReLU backbone.

    Used by Model 1 / 3 / 4 / 5 / 6 (no BN) and Model 2 (with BN).
    """
    layers: list = [Conv2D(32, (3, 3), input_shape=input_shape)]
    if use_batch_norm:
        layers.append(BatchNormalization())
    layers += [LeakyReLU(alpha=0.1), MaxPooling2D((2, 2))]

    for filters in (64, 128, 256):
        layers.append(Conv2D(filters, (3, 3)))
        if use_batch_norm:
            layers.append(BatchNormalization())
        layers += [LeakyReLU(alpha=0.1), MaxPooling2D((2, 2))]

    layers.append(Flatten())

    layers.append(Dense(256))
    if use_batch_norm:
        layers.append(BatchNormalization())
    layers += [LeakyReLU(alpha=0.1), Dropout(0.5)]

    layers.append(Dense(128))
    if use_batch_norm:
        layers.append(BatchNormalization())
    layers += [LeakyReLU(alpha=0.1), Dropout(0.3)]

    layers.append(Dense(NUM_CLASSES, activation="softmax"))
    return Sequential(layers, name=name)


def build_model1(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 1: 4 conv blocks, LeakyReLU, dropout 0.5/0.3."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=False, name="model1")


def build_model2(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 2: Model 1 + BatchNormalization after each Conv/Dense."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=True, name="model2")


def build_model3(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 3: same architecture as Model 1; trained with augmentation."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=False, name="model3")


def build_model4(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 4: same architecture as Model 3; trained on HSV-encoded inputs."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=False, name="model4")


def build_model5(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 5: Model 3 architecture, optimizer set by factory (AdamW)."""
    shape = _default_shape(input_shape, (64, 64, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=False, name="model5")


def build_model6(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Model 6: Model 5 architecture at 128x128 input resolution."""
    shape = _default_shape(input_shape, (128, 128, 3))
    return _build_4block_leakyrelu(shape, use_batch_norm=False, name="model6")


def build_vgg16(input_shape: tuple[int, int, int] | None = None) -> Model:
    """Transfer-learning model: frozen ImageNet VGG16 + custom dense head."""
    shape = _default_shape(input_shape, (64, 64, 3))
    base = VGG16(weights="imagenet", include_top=False, input_shape=shape)
    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = Dropout(0.5)(x)
    x = Dense(128)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = Dropout(0.3)(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)
    return Model(inputs=base.input, outputs=output, name="vgg16_transfer")
