"""Evaluate a trained model on the test split.

Prints per-class precision/recall/F1 and a confusion matrix (the reading vs
studying vs computer_work confusion is the thing to watch), and saves a PNG.

Usage:
  python -m src.evaluate                         # evaluates artifacts/best.keras
  python -m src.evaluate --model artifacts/x.keras
  python -m src.evaluate --tflite artifacts/model_int8.tflite
"""
from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .config import Config
from .data.dataset import make_dataset


def _predict_keras(model_path: str, ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    model = tf.keras.models.load_model(model_path)
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        y_pred.append(np.argmax(p, axis=1))
        y_true.append(np.argmax(y.numpy(), axis=1))
    return np.concatenate(y_true), np.concatenate(y_pred)


def _predict_tflite(tflite_path: str, ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    y_true, y_pred = [], []
    for x, y in ds:
        for i in range(x.shape[0]):
            img = x[i].numpy()
            if inp["dtype"] in (np.uint8, np.int8):
                q = img / in_scale + in_zp if in_scale else img
                img = np.clip(np.round(q), np.iinfo(inp["dtype"]).min,
                              np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
            interp.set_tensor(inp["index"], img[None, ...])
            interp.invoke()
            p = interp.get_tensor(out["index"])[0]
            y_pred.append(int(np.argmax(p)))
        y_true.append(np.argmax(y.numpy(), axis=1))
    return np.concatenate(y_true), np.array(y_pred)


def evaluate(cfg: Config, model_path: str | None, tflite_path: str | None) -> None:
    ds = make_dataset(cfg, "test", training=False)
    classes = cfg.classes
    if tflite_path:
        y_true, y_pred = _predict_tflite(tflite_path, ds)
        tag = f"TFLite: {tflite_path}"
    else:
        model_path = model_path or str(cfg.path("artifacts_dir") / "best.keras")
        y_true, y_pred = _predict_keras(model_path, ds)
        tag = f"Keras: {model_path}"

    print(f"\n=== {tag} ===")
    print(classification_report(y_true, y_pred, target_names=classes,
                                digits=3, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("Confusion matrix (rows=true, cols=pred):")
    print("       " + " ".join(f"{c[:7]:>7}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c[:7]:>7} " + " ".join(f"{v:7d}" for v in cm[i]))

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        fig.tight_layout()
        out = cfg.path("artifacts_dir") / "confusion_matrix.png"
        fig.savefig(out, dpi=120)
        print(f"Saved {out}")
    except Exception as e:  # pragma: no cover
        print(f"(skipped plot: {e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tflite", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    evaluate(Config.load(args.config), args.model, args.tflite)


if __name__ == "__main__":
    main()
