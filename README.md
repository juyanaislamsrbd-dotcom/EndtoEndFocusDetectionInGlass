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
- Classes (5): `reading, studying, computer_work, phone_scrolling, other`.
  `distracted_classes` (drives the audio warning) = `phone_scrolling`.
- Preprocessing mirrors HandObjectDetection: **ROI crop `[0.15, 0.25, 1.0, 1.0]`
  → letterbox to 224** (matches `ROI_CROP_LEFT=0.15`, `ROI_CROP_TOP=0.25` in the
  glasses app's `ModelViewModel.kt`), so train-time == glass-time.

## Pipeline
Two-phase strategy: **pretrain a base** on public egocentric data, then
**fine-tune on real glasses frames** (see [Data](#data) for why). Steps 3a/3b are
alternative frame sources — run whichever dataset(s) you have; they all append to
the same `data/frames/` + manifest.

| Step | Command |
|---|---|
| 1. Install | `pip install -r requirements.txt` |
| 2. Get data | download a dataset into `data/raw/` (see [Data](#data)) |
| 3a. Extract frames — UESTC (primary) | `python -m src.data.extract_uestc` |
| 3b. Extract frames — Charades (alt) | `python -m src.data.extract_frames --csv data/raw/CharadesEgo/CharadesEgo_v1_train_only1st.csv --videos-dir <videos> --classes-txt data/raw/CharadesEgo/Charades_v1_classes.txt` |
| 4. Build splits | `python -m src.data.build_splits` |
| 5. Train base | `python -m src.train` |
| 6. Evaluate (float) | `python -m src.evaluate` |
| 7. Fine-tune on glasses data | `python -m src.train --init-model artifacts/best.keras` (after dropping glasses frames into `data/frames/` + rebuilding splits) |
| 8. Export INT8 | `python -m src.export_tflite` |
| 9. Evaluate (INT8) | `python -m src.evaluate --tflite artifacts/model_int8.tflite` |

Everything is driven by [`configs/config.yaml`](configs/config.yaml). Frames are
ROI-cropped + letterboxed **once at extraction time**, so if you change
`input.size` or `input.roi` you must re-extract.

## Data
No public dataset matches the on-glasses domain exactly, so public data is the
**pretrain base** and real glasses captures do the **fine-tune** (step 7). The
base ceiling depends on dataset fit — ranked best-first:

**1. UESTC-MMEA-CL (primary base).** Multimodal egocentric dataset shot on smart
glasses (640×480 + synchronized accel/gyro), 32 activities × ~200 *clean*
single-activity clips. Near-1:1 class overlap (reading, writing→studying,
type-PC→computer_work, play/type-phone→phone_scrolling; 20 misc classes→`other`;
locomotion → the IMU model). Loader: `src/data/extract_uestc.py`; mapping in the
`uestc:` block of `config.yaml`. **Academic use only** (fine for research/POC).
Get it from the [ivipc lab page](https://ivipclab.github.io/publication_uestc-mmea-cl/mmea-cl/);
extract to `data/raw/UESTC-MMEA-CL/video/<N>_<class>/*.mp4`.

**2. BON (supplement, office/monitor).** Chest-mounted, 18 office activities —
the only source with desktop-**monitor** coverage ("Read from computer screen",
"Typeset keyboard"). Open-access on [IEEE DataPort](https://ieee-dataport.org/open-access/bon-egocentric-vision-dataset-office-activity-recognition).
Loader TBD (per-segment annotations).

**3. Charades-Ego (supplement / bootstrap).** Scripted home activities, held-phone
ego view. Noisy (multi-action segments → ~46% base ceiling on its own), but
usable for extra volume. `src/data/extract_frames.py` keyword-maps its labels
(`src/data/label_mapping.py`); non-target activities become `other`. Put videos +
CSVs + `Charades_v1_classes.txt` under `data/raw/CharadesEgo/`.

**4. Own glasses data (the fine-tune, and the real fix).** Capture through the
exact deployment ROI, drop labeled frames into `data/frames/<class>/` with an
`all_frames.csv` (`path,label,video_id`, using a real capture-session id), rebuild
splits, and fine-tune (step 7). This is what closes the domain gap and covers
cases public data can't (hands-free phone on a table, desktop monitors).

## Deliverable
`artifacts/model_int8.tflite` + an accuracy report (`confusion_matrix.png`).
The deployment project compiles this for the Hexagon NPU via the QNN delegate.

## Notes
- **GPU on Windows:** TF > 2.10 is CPU-only on native Windows; use WSL2/Colab
  for GPU, or pin TF 2.10. v1 transfer-learning trains fine on CPU.
- **`studying`** can overlap `reading` (writing-in-notebook vs reading-a-book);
  watch that cell in the confusion matrix and merge via `label_merge` in the
  config if not separable. UESTC's clean `writing` clips should help.
- **Overfitting:** `train.finetune_unfreeze_layers` keeps early backbone blocks
  frozen (only the top ~N layers adapt) — the main knob against a large
  train/val gap on noisy data. `null` = unfreeze everything.
- **`other` balance:** `extract.other_per_video` caps how many non-target
  segments per video become `other`, so it doesn't swamp the target classes.
