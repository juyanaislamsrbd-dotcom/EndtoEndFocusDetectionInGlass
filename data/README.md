# Data

Everything here is gitignored (large / regenerable).

## Expected layout
```
data/
├─ raw/
│  └─ CharadesEgo/
│     ├─ videos/                    # *.mp4 (egocentric ids end in "EGO")
│     ├─ CharadesEgo_v1_train.csv
│     ├─ CharadesEgo_v1_test.csv
│     └─ Charades_v1_classes.txt    # class id -> description
├─ frames/                          # produced by extract_frames.py
│  ├─ reading/  computer_work/  phone_scrolling/  other/   # (studying: own-data only)
└─ manifests/                       # produced by extract_frames + build_splits
   ├─ all_frames.csv
   ├─ train.csv  val.csv  test.csv
```

## Getting Charades-Ego
Official project page: **Allen Institute for AI — Charades-Ego**
(search "Charades-Ego prior.allenai.org"). Download from there:
1. the **annotations** zip (small) → gives the two CSVs + `Charades_v1_classes.txt`,
2. the **480p video** tarball (large, ~tens of GB) → extract `*.mp4` into `raw/CharadesEgo/videos/`.

Grab the links from the official page (don't trust hardcoded URLs — they change).
Only the egocentric videos (ids ending in `EGO`) are used by default.

## Fallback: own glasses data
If public-data accuracy is poor, drop labeled glasses frames directly into
`data/frames/<class>/`, write an `all_frames.csv` (`path,label,video_id`), then
run `python -m src.data.build_splits`. Use a real capture-session id as
`video_id` so the split keeps a session's frames together.
