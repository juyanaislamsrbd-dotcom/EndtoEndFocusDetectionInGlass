"""Extract labeled frames from Charades-Ego videos into data/frames + a manifest.

Charades-Ego ships:
  * CharadesEgo_v1_train.csv / _test.csv  — rows with `id`, `actions`
    (";"-separated "cXXX start end" triples), `length`.
  * Charades_v1_classes.txt               — class id -> description.
  * the .mp4 videos. First-person (egocentric) ids end in "EGO".

For each egocentric video we:
  * map each action segment's class id -> our class via keyword rules,
  * sample frames inside matched segments,
  * optionally sample `other` frames from gaps with no target action,
  * apply the SAME roi-crop+letterbox as the glass, save jpg, append manifest.

Usage:
  python -m src.data.extract_frames \
      --csv data/raw/CharadesEgo/CharadesEgo_v1_train.csv \
      --videos-dir data/raw/CharadesEgo/videos \
      --classes-txt data/raw/CharadesEgo/Charades_v1_classes.txt
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..config import Config
from ..preprocess import roi_crop_letterbox
from .label_mapping import load_charades_classes, map_description


def _parse_actions(field: str) -> list[tuple[str, float, float]]:
    out = []
    for chunk in field.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        cid, start, end = chunk.split(" ")
        out.append((cid, float(start), float(end)))
    return out


def _sample_times(start: float, end: float, fps: float, cap: int) -> list[float]:
    if end <= start:
        return [start]
    n = min(cap, max(1, int((end - start) * fps)))
    if n == 1:
        return [(start + end) / 2.0]
    step = (end - start) / n
    return [start + step * (i + 0.5) for i in range(n)]


def extract(cfg: Config, csv_path: str, videos_dir: str, classes_txt: str,
            ego_only: bool = True, sample_other: bool = True) -> None:
    classes = cfg.classes
    roi = tuple(cfg["input"]["roi"])
    size = cfg.input_size
    pad = int(cfg["input"]["letterbox_pad"])
    fps = float(cfg["extract"]["fps"])
    cap = int(cfg["extract"]["max_frames_per_segment"])
    other_cap = int(cfg["extract"].get("other_per_video", 2))
    quality = int(cfg["extract"]["jpeg_quality"])
    merge = cfg.get("label_merge") or {}

    id2desc = load_charades_classes(classes_txt)
    frames_dir = cfg.path("frames_dir")
    for c in classes:
        (frames_dir / c).mkdir(parents=True, exist_ok=True)

    manifest_path = cfg.path("manifests_dir") / "all_frames.csv"
    cfg.path("manifests_dir").mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(csv_path, newline="", encoding="utf-8") as f, \
         open(manifest_path, "a", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        if mf.tell() == 0:
            writer.writerow(["path", "label", "video_id"])

        rows = list(csv.DictReader(f))
        for row in tqdm(rows, desc="videos"):
            vid = row["id"]
            if ego_only and not vid.endswith("EGO"):
                continue
            video_file = Path(videos_dir) / f"{vid}.mp4"
            if not video_file.exists():
                continue

            actions = _parse_actions(row.get("actions", "") or "")
            # build (time, our_class) sampling plan
            plan: list[tuple[float, str]] = []
            other_times: list[float] = []      # non-target activities -> `other`
            for cid, start, end in actions:
                desc = id2desc.get(cid, "")
                cls = map_description(desc, classes, merge)
                if cls is None:
                    # A non-target ACTIVITY (cooking, drinking, eating, ...).
                    # These are the best negatives for `other` and were being
                    # discarded before — keep one frame per segment (mid-point).
                    other_times.append((start + end) / 2.0)
                    continue
                for t in _sample_times(start, end, fps, cap):
                    plan.append((t, cls))

            # Add `other`, capped per video so the 30+ non-target segments a
            # video can have don't swamp the target classes (evenly subsampled).
            if sample_other and "other" in classes and other_times:
                if len(other_times) > other_cap:
                    step = len(other_times) / other_cap
                    other_times = [other_times[int(i * step)]
                                   for i in range(other_cap)]
                for t in other_times:
                    plan.append((t, "other"))

            if not plan:
                continue

            cap_v = cv2.VideoCapture(str(video_file))
            for t, cls in plan:
                cap_v.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap_v.read()
                if not ok or frame is None:
                    continue
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                out = roi_crop_letterbox(frame, roi, size, pad)
                out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                fname = f"{vid}_{int(t*1000):07d}.jpg"
                fpath = frames_dir / cls / fname
                cv2.imwrite(str(fpath), out_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, quality])
                writer.writerow([os.path.relpath(fpath, cfg.root), cls, vid])
                n_written += 1
            cap_v.release()

    print(f"Wrote {n_written} frames -> {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--classes-txt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-ego-only", action="store_true")
    ap.add_argument("--no-other", action="store_true")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.ensure_dirs()
    extract(cfg, args.csv, args.videos_dir, args.classes_txt,
            ego_only=not args.no_ego_only, sample_other=not args.no_other)


if __name__ == "__main__":
    main()
