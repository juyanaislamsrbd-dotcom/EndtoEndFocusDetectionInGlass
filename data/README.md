# Data

Everything here is gitignored (large / regenerable).

## Expected layout
```
data/
├─ raw/
│  ├─ UESTC-MMEA-CL/                 # PRIMARY base (glasses + IMU); academic-only
│  │  ├─ video/<N>_<class>/*.mp4     # folder-per-class (e.g. 5_reading/*.mp4)
│  │  └─ sensor/<N>_<class>/*.csv    # synced accel/gyro (for the IMU model)
│  └─ CharadesEgo/                   # supplement / bootstrap
│     ├─ CharadesEgo_v1_*.csv        #   (videos live wherever; pass --videos-dir)
│     └─ Charades_v1_classes.txt     # class id -> description
├─ frames/                          # produced by any extractor (ROI-cropped 224)
│  ├─ reading/ studying/ computer_work/ phone_scrolling/ other/
└─ manifests/                       # produced by extractors + build_splits
   ├─ all_frames.csv                # path,label,video_id (dedup by path)
   ├─ train.csv  val.csv  test.csv  # split BY video_id (no frame leakage)
```

## Getting the datasets
- **UESTC-MMEA-CL (primary):** [ivipc lab page](https://ivipclab.github.io/publication_uestc-mmea-cl/mmea-cl/)
  → download portal (or email the lab). Extract to `raw/UESTC-MMEA-CL/`. Run
  `python -m src.data.extract_uestc`. Mapping/exclusions in the `uestc:` block of
  `configs/config.yaml`.
- **BON (office/monitor supplement):** open-access on
  [IEEE DataPort](https://ieee-dataport.org/open-access/bon-egocentric-vision-dataset-office-activity-recognition)
  (needs an IEEE DataPort login). Loader TBD.
- **Charades-Ego (supplement):** Allen Institute for AI page
  (search "Charades-Ego prior.allenai.org") — grab the annotations zip + a video
  tarball. Only egocentric ids (ending in `EGO`) are used. Run `extract_frames`
  with `--videos-dir` pointing at the `*.mp4`.

## Fallback: own glasses data
If public-data accuracy is poor, drop labeled glasses frames directly into
`data/frames/<class>/`, write an `all_frames.csv` (`path,label,video_id`), then
run `python -m src.data.build_splits`. Use a real capture-session id as
`video_id` so the split keeps a session's frames together.
