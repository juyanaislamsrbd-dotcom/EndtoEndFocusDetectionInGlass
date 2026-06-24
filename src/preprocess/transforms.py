"""ROI crop + letterbox preprocessing.

This MUST match the on-glass preprocessing in the HandObjectDetection project
(crop to bottom-right ROI, then letterbox to a square) so that the frames the
model trains on look exactly like what the glasses camera will feed it at
inference time. Adjust `roi` in config.yaml to match HandObjectDetection.

Two implementations share one definition:
  * np_preprocess  — NumPy/OpenCV, for frame extraction, calibration, on-device-
                     equivalent inference and unit checks.
  * tf_preprocess  — pure-TF graph op, for the tf.data training pipeline.

Both return float32 in [0, 255]. MobileNetV3 (include_preprocessing=True)
applies its own rescaling internally, so we feed raw [0,255] pixel values.
"""
from __future__ import annotations

import numpy as np

try:  # TF is optional for pure-NumPy use (e.g. frame extraction)
    import tensorflow as tf
except Exception:  # pragma: no cover
    tf = None


# --------------------------------------------------------------------------
# NumPy path
# --------------------------------------------------------------------------
def roi_crop_letterbox(
    image: np.ndarray,
    roi: tuple[float, float, float, float],
    size: int,
    pad: int = 114,
) -> np.ndarray:
    """Crop fractional ROI then letterbox to `size`x`size`. Returns uint8 RGB."""
    import cv2

    h, w = image.shape[:2]
    l, t, r, b = roi
    x0, y0 = int(round(l * w)), int(round(t * h))
    x1, y1 = int(round(r * w)), int(round(b * h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
    crop = image[y0:y1, x0:x1]

    ch, cw = crop.shape[:2]
    scale = min(size / cw, size / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def np_preprocess(
    image: np.ndarray,
    roi: tuple[float, float, float, float],
    size: int,
    pad: int = 114,
) -> np.ndarray:
    """Full preprocess -> float32 [0,255], shape (size,size,3)."""
    out = roi_crop_letterbox(image, roi, size, pad)
    return out.astype(np.float32)


# --------------------------------------------------------------------------
# TensorFlow path (graph op for tf.data)
# --------------------------------------------------------------------------
def tf_preprocess(image, roi, size: int, pad: int = 114):
    """TF graph version of roi_crop_letterbox. `image` is uint8/float HWC RGB."""
    assert tf is not None, "TensorFlow not available"
    image = tf.cast(image, tf.float32)
    shape = tf.shape(image)
    h = tf.cast(shape[0], tf.float32)
    w = tf.cast(shape[1], tf.float32)

    l, t, r, b = roi
    x0 = tf.cast(tf.round(l * w), tf.int32)
    y0 = tf.cast(tf.round(t * h), tf.int32)
    x1 = tf.cast(tf.round(r * w), tf.int32)
    y1 = tf.cast(tf.round(b * h), tf.int32)
    crop = image[y0:y1, x0:x1, :]

    cshape = tf.shape(crop)
    ch = tf.cast(cshape[0], tf.float32)
    cw = tf.cast(cshape[1], tf.float32)
    scale = tf.minimum(size / cw, size / ch)
    nw = tf.maximum(1, tf.cast(tf.round(cw * scale), tf.int32))
    nh = tf.maximum(1, tf.cast(tf.round(ch * scale), tf.int32))
    resized = tf.image.resize(crop, [nh, nw], method="area")

    pad_w = size - nw
    pad_h = size - nh
    ox = pad_w // 2
    oy = pad_h // 2
    resized = tf.pad(
        resized,
        [[oy, pad_h - oy], [ox, pad_w - ox], [0, 0]],
        constant_values=float(pad),
    )
    resized = tf.ensure_shape(resized, [size, size, 3])
    return resized
