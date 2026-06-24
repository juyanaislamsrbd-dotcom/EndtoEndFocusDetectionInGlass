"""Export the trained Keras model to a full-integer INT8 TFLite file.

This is the project deliverable: a glasses-ready model the deployment project
compiles for the AR1 Hexagon NPU (TFLite + QNN delegate). We use full-integer
PTQ with a representative dataset drawn from the training frames; input/output
are uint8 so the on-device pipeline can hand raw pixels straight in.

Usage: python -m src.export_tflite
Outputs: artifacts/model_int8.tflite
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import Config


def _representative_dataset(cfg: Config, n: int = 300):
    df = pd.read_csv(cfg.path("manifests_dir") / "train.csv")
    df = df.sample(min(n, len(df)), random_state=int(cfg["train"]["seed"]))
    size = cfg.input_size

    def gen():
        for p in df["path"]:
            raw = tf.io.read_file(str(cfg.root / p))
            img = tf.io.decode_jpeg(raw, channels=3)
            img = tf.cast(tf.ensure_shape(img, [size, size, 3]), tf.float32)
            yield [img[None, ...]]
    return gen


def export(cfg: Config, model_path: str | None) -> None:
    model_path = model_path or str(cfg.path("artifacts_dir") / "best.keras")
    model = tf.keras.models.load_model(model_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = _representative_dataset(cfg)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite = converter.convert()
    out = cfg.path("artifacts_dir") / "model_int8.tflite"
    out.write_bytes(tflite)
    print(f"Saved {out}  ({len(tflite)/1024/1024:.2f} MB)")
    print("Next: evaluate INT8 accuracy with "
          f"`python -m src.evaluate --tflite {out}` and compare to float.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    export(Config.load(args.config), args.model)


if __name__ == "__main__":
    main()
