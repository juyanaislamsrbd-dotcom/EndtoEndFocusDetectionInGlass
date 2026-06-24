# End-to-End Focus Detection in Glass

On-glass focus/distraction detection for smart glasses (Snapdragon **AR1 Gen1**
SoC + **RT595** MCU). The full loop runs on the glasses, no phone:

```
RT595 IMU gate ─wake─▶ AR1 captures frame ─▶ activity model (Hexagon NPU)
        │                                              │
        └─ still/walking/running (IMU)        reading / studying / computer_work
                                              phone_scrolling / other
                          fuse ─▶ distracted? ─▶ play audio warning ─▶ sleep
```

**This repo builds the image brain** — a lightweight single-frame activity
classifier — and exports it as an INT8 TFLite file for the AR1's NPU.
Locomotion comes from the IMU; talking (later) from the mic; a downstream
fusion step combines them. See the architecture rationale in the project notes.

## Why this split
A single still frame can't see motion (walking/running) or hear speech
(talking), so those go to the IMU/mic. The image model only separates the
visually-distinct hand/eye activities — which keeps it small and accurate.

## Model (v1 target)
- **MobileNetV3-Small @ 224, INT8** — **~1.1 MB** measured (`include_top=False`,
  ~942K params), single-digit-ms on the NPU.
- Classes (v1): `reading, computer_work, phone_scrolling, other`.
  (`studying` deferred — Charades-Ego has no studying class; add it back with
  own-data later.)
- Preprocessing mirrors HandObjectDetection (ROI crop → letterbox) so train-time
  matches glass-time.

## Pipeline
| Step | Command |
|---|---|
| 1. Install | `pip install -r requirements.txt` |
| 2. Get data | download Charades-Ego into `data/raw/` (see below) |
| 3. Extract frames | `python -m src.data.extract_frames --csv data/raw/CharadesEgo/CharadesEgo_v1_train_only1st.csv --videos-dir data/raw/CharadesEgo/videos --classes-txt data/raw/CharadesEgo/Charades_v1_classes.txt` |
| 4. Build splits | `python -m src.data.build_splits` |
| 5. Train | `python -m src.train` |
| 6. Evaluate (float) | `python -m src.evaluate` |
| 7. Export INT8 | `python -m src.export_tflite` |
| 8. Evaluate (INT8) | `python -m src.evaluate --tflite artifacts/model_int8.tflite` |

Everything is driven by [`configs/config.yaml`](configs/config.yaml).

## Data: Charades-Ego
Public first-person activity dataset. Download the videos +
`CharadesEgo_v1_train.csv` + `Charades_v1_classes.txt` from the official site
into `data/raw/CharadesEgo/`. Egocentric clips have ids ending in `EGO`. The
extractor keyword-maps Charades action labels onto our 5 classes
(`src/data/label_mapping.py` — tune the rules as you inspect the buckets).

If public-data accuracy is poor, the fallback is to collect + label frames from
the actual glasses (drop them into `data/frames/<class>/` and rebuild splits).

## Deliverable
`artifacts/model_int8.tflite` + an accuracy report (`confusion_matrix.png`).
The deployment project compiles this for the Hexagon NPU via the QNN delegate.

## Notes
- **GPU on Windows:** TF > 2.10 is CPU-only on native Windows; use WSL2/Colab
  for GPU, or pin TF 2.10. v1 transfer-learning trains fine on CPU.
- **`studying`** overlaps `reading`/`computer_work`; merge it via `label_merge`
  in the config if the confusion matrix shows it's not separable.
