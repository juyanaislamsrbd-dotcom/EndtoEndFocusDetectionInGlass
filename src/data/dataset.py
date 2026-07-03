"""tf.data pipelines built from the split manifest CSVs.

Frames on disk are ALREADY roi-cropped + letterboxed to input_size (baked in at
extraction time, so train-time == glass-time). This pipeline therefore just
decodes, casts to float32 [0,255], and (for train) augments. If you change
`input.size` or `input.roi` in config, re-run extraction.
"""
from __future__ import annotations

import pandas as pd
import tensorflow as tf

from ..config import Config

AUTOTUNE = tf.data.AUTOTUNE


def _index_map(classes: list[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(classes)}


def _augment(img: tf.Tensor) -> tf.Tensor:
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=25.0)       # [0,255] scale
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
    img = tf.image.random_hue(img, max_delta=0.03)
    # Small random zoom-in (scale 0.85-1.0) to break background memorization.
    size = tf.shape(img)[0]
    sc = tf.random.uniform([], 0.85, 1.0)
    ch = tf.cast(tf.cast(size, tf.float32) * sc, tf.int32)
    img = tf.image.random_crop(img, [ch, ch, 3])
    img = tf.image.resize(img, [size, size], method="area")
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img


def _decode(path: tf.Tensor, size: int) -> tf.Tensor:
    raw = tf.io.read_file(path)
    img = tf.io.decode_jpeg(raw, channels=3)
    img = tf.ensure_shape(img, [size, size, 3])
    return tf.cast(img, tf.float32)


def make_dataset(cfg: Config, split: str, training: bool) -> tf.data.Dataset:
    df = pd.read_csv(cfg.path("manifests_dir") / f"{split}.csv")
    idx = _index_map(cfg.classes)
    paths = [str(cfg.root / p) for p in df["path"].tolist()]
    labels = [idx[l] for l in df["label"].tolist()]
    size = cfg.input_size

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 4096), seed=int(cfg["train"]["seed"]),
                        reshuffle_each_iteration=True)

    def _load(path, label):
        img = _decode(path, size)
        if training and cfg["train"]["augment"]:
            img = _augment(img)
        return img, tf.one_hot(label, cfg.num_classes)

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(int(cfg["train"]["batch_size"]))
    return ds.prefetch(AUTOTUNE)


def compute_class_weights(cfg: Config) -> dict[int, float] | None:
    if cfg["train"].get("class_weight") != "auto":
        return None
    df = pd.read_csv(cfg.path("manifests_dir") / "train.csv")
    idx = _index_map(cfg.classes)
    counts = df["label"].map(idx).value_counts().to_dict()
    total = sum(counts.values())
    n = cfg.num_classes
    return {i: total / (n * counts.get(i, 1)) for i in range(n)}
