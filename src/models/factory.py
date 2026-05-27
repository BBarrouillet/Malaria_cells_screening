"""Model factory: build and compile a model by name.

Use this from training scripts:

    >>> from malaria_detection.models import get_model
    >>> model = get_model("model5", input_shape=(64, 64, 3))

The factory selects the optimizer and hyperparameters appropriate for each
architecture.
"""

from __future__ import annotations

from typing import Callable

from tensorflow.keras import Model

from malaria_detection.models import architectures as A


def _compile_adam(model: Model) -> Model:
    from tensorflow.keras.optimizers import Adam

    model.compile(
        optimizer=Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _compile_adamw(learning_rate: float, weight_decay: float = 1e-4) -> Callable[[Model], Model]:
    def _compile(model: Model) -> Model:
        from tensorflow.keras.optimizers import AdamW

        model.compile(
            optimizer=AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model
    return _compile


# Registry mapping ``model name`` -> (builder, compiler, default_input_shape).
# ``default_input_shape`` is used if the caller doesn't pass an explicit
# input_shape.
_REGISTRY: dict[str, dict] = {
    "base_cnn": {
        "build": A.build_base_cnn,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Baseline 2-conv-block CNN with ReLU. Adam optimizer.",
    },
    "model1": {
        "build": A.build_model1,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Deeper 4-conv-block CNN with LeakyReLU and dropout 0.5/0.3.",
    },
    "model2": {
        "build": A.build_model2,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Model 1 + BatchNormalization.",
    },
    "model3": {
        "build": A.build_model3,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Model 1 trained with augmentation. Enable --augment.",
    },
    "model4": {
        "build": A.build_model4,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Model 3 architecture on HSV-encoded inputs. Set color_space=hsv.",
    },
    "model5": {
        "build": A.build_model5,
        "compile": _compile_adamw(learning_rate=5e-4, weight_decay=1e-4),
        "default_input_shape": (64, 64, 3),
        "description": "Model 3 + AdamW (lr=5e-4, wd=1e-4).",
    },
    "model6": {
        "build": A.build_model6,
        "compile": _compile_adamw(learning_rate=1e-3, weight_decay=1e-4),
        "default_input_shape": (128, 128, 3),
        "description": "Model 5 architecture at 128x128 input resolution.",
    },
    "vgg16": {
        "build": A.build_vgg16,
        "compile": _compile_adam,
        "default_input_shape": (64, 64, 3),
        "description": "Frozen ImageNet VGG16 with custom dense head.",
    },
}

AVAILABLE_MODELS: tuple[str, ...] = tuple(_REGISTRY.keys())


def get_model(
    name: str,
    input_shape: tuple[int, int, int] | None = None,
    compile_model: bool = True,
) -> Model:
    """Build (and optionally compile) a model by name.

    Args:
        name: One of :data:`AVAILABLE_MODELS`.
        input_shape: ``(H, W, C)``. Defaults to the architecture's standard
            shape (64x64x3 for most models, 128x128x3 for Model 6).
        compile_model: If True, returns a compiled model ready for ``.fit``.

    Returns:
        A Keras ``Model`` instance.
    """
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown model name: {name!r}. "
            f"Available: {AVAILABLE_MODELS}"
        )
    entry = _REGISTRY[key]
    shape = tuple(input_shape) if input_shape else entry["default_input_shape"]
    model = entry["build"](shape)
    if compile_model:
        model = entry["compile"](model)
    return model


def describe(name: str) -> str:
    """Return a short human-readable description of a model architecture."""
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model name: {name!r}")
    return _REGISTRY[key]["description"]


def default_input_shape(name: str) -> tuple[int, int, int]:
    """Return the standard input shape for this architecture."""
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model name: {name!r}")
    return tuple(_REGISTRY[key]["default_input_shape"])
