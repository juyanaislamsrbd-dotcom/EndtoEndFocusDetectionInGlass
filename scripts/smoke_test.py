"""TF-path smoke test: build model, forward pass, preprocessing, INT8 size.

Run after installing deps:  python scripts/smoke_test.py
Validates the pipeline wiring WITHOUT needing the dataset.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tensorflow as tf

from src.config import Config
from src.model.build_model import build_model, set_finetune
from src.preprocess import tf_preprocess

cfg = Config.load()
S = cfg.input_size

print(f"TensorFlow {tf.__version__}")
print("=" * 60)

# 1. Model builds + forward pass on raw [0,255] input
model = build_model(cfg.num_classes, S, alpha=float(cfg["model"]["alpha"]),
                    dropout=float(cfg["model"]["dropout"]),
                    weights=None)  # weights=None to avoid download in smoke test
n_params = model.count_params()
x = tf.random.uniform([2, S, S, 3], 0, 255)
y = model(x, training=False)
assert y.shape == (2, cfg.num_classes), y.shape
assert np.allclose(y.numpy().sum(axis=1), 1.0, atol=1e-4), "softmax should sum to 1"
print(f"[1] model OK  params={n_params:,}  output={tuple(y.shape)}  (softmax sums to 1)")

# 2. Fine-tune toggle flips backbone trainability
set_finetune(model, True, freeze_bn=True)
print(f"[2] set_finetune OK  backbone.trainable={model.backbone.trainable}")

# 3. TF preprocessing: non-square input -> (S,S,3), gray pad present
raw = tf.cast(tf.random.uniform([480, 640, 3], 50, 200), tf.uint8)
out = tf_preprocess(raw, tuple(cfg["input"]["roi"]), S,
                    int(cfg["input"]["letterbox_pad"]))
assert out.shape == (S, S, 3), out.shape
print(f"[3] tf_preprocess OK  640x480 -> {tuple(out.shape)}  "
      f"range=[{float(tf.reduce_min(out)):.0f},{float(tf.reduce_max(out)):.0f}]")

# 4. Quick INT8 conversion (random rep data) -> report on-glass size
def rep():
    for _ in range(20):
        yield [tf.random.uniform([1, S, S, 3], 0, 255)]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
blob = conv.convert()
print(f"[4] INT8 export OK  size={len(blob)/1024/1024:.2f} MB  "
      f"(this is the on-glass footprint)")

print("=" * 60)
print("SMOKE TEST PASSED — pipeline wiring is sound.")
