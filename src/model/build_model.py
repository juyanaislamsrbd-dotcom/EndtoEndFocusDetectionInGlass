"""MobileNetV3-Small classifier head for on-glass focus detection.

Chosen for INT8/Hexagon-friendliness and a tiny footprint (~2.5-3 MB INT8).
`include_preprocessing=True` keeps the [0,255]->normalized rescaling inside the
graph, so both training and the exported TFLite take raw pixel values.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(
    num_classes: int,
    input_size: int = 224,
    alpha: float = 1.0,
    dropout: float = 0.2,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(input_size, input_size, 3),
        alpha=alpha,
        include_top=False,
        weights=weights,
        pooling="avg",
        include_preprocessing=True,  # expects raw [0,255] inputs
    )
    backbone.trainable = False  # stage 1: frozen; train.py unfreezes for stage 2

    inputs = tf.keras.Input(shape=(input_size, input_size, 3), name="image")
    x = backbone(inputs, training=False)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = models.Model(inputs, outputs, name="focus_mobilenetv3s")
    model.backbone = backbone  # handle for (un)freezing
    return model


def set_finetune(model: tf.keras.Model, trainable: bool = True,
                 freeze_bn: bool = True, unfreeze_last_n: int | None = None) -> None:
    """Unfreeze the backbone for stage-2 fine-tuning, keeping BN layers frozen
    (standard transfer-learning practice for small datasets).

    `unfreeze_last_n`: if set, only the LAST N backbone layers are trainable and
    everything earlier stays frozen. On noisy/small data this is a strong
    regularizer — the generic early features are kept, only the top adapts,
    which cuts the train/val overfitting gap. None = unfreeze the whole backbone.
    """
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return
    backbone.trainable = trainable
    if not trainable:
        return
    n_layers = len(backbone.layers)
    cutoff = 0 if unfreeze_last_n is None else max(0, n_layers - unfreeze_last_n)
    for i, layer in enumerate(backbone.layers):
        if i < cutoff:
            layer.trainable = False
        elif freeze_bn and isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
