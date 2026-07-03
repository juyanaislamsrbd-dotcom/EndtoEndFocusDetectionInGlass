"""Extract labeled frames from the UESTC-MMEA-CL glasses dataset -> data/frames.

UESTC-MMEA-CL is a multimodal first-person dataset shot on smart glasses
(Kuaiyan Vision, 640x480 @ 25fps + synchronized accel/gyro). Unlike Charades-Ego
it is CLEAN: each clip is a single activity, laid out folder-per-class:

    <video_root>/<N>_<class>/<clip>.mp4        e.g. video/5_reading/0001.mp4

So there is no keyword mapping / segment parsing here — the folder *is* the
label. We map each UESTC class onto one of our classes (config `uestc.target_map`),
skip `uestc.exclude` (locomotion etc.), and route everything else to `other`.
Frames are sampled uniformly across each clip, roi-cropped+letterboxed (config
`uestc.roi`, default full-frame), and appended to the same manifest the Charades
extractor and build_splits use, so the rest of the pipeline is unchanged.

Usage:
  python -m src.data.extract_uestc                       # uses config.yaml
  python -m src.data.extract_uestc --video-root PATH     # override root
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import cv2
from tqdm import tqdm

from ..config import Config
from ..preprocess import roi_crop_letterbox


def _norm(name: str) -> str:
    """Normalize a class token so 'type-PC', 'type_pc', 'Type PC' all match."""
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def _class_from_dir(dirname: str) -> str:
    """'5_reading' -> 'reading', '14_type-PC' -> 'type-PC'. Strip leading 'N_'."""
    stem = dirname
    if "_" in dirname:
        head, rest = dirname.split("_", 1)
        if head.isdigit():
            stem = rest
    return stem


def _sample_times(duration: float, fps: float, cap: int) -> list[float]:
    if duration <= 0:
        return [0.0]
    n = min(cap, max(1, int(duration * fps)))
    if n == 1:
        return [duration / 2.0]
    step = duration / n
    return [step * (i + 0.5) for i in range(n)]


def _resolve_label(uestc_cls: str, target_norm: dict[str, str],
                   exclude_norm: set[str], other_from_rest: bool) -> str | None:
    key = _norm(uestc_cls)
    if key in target_norm:
        return target_norm[key]
    if key in exclude_norm:
        return None
    return "other" if other_from_rest else None


def extract(cfg: Config, video_root: str) -> None:
    u = cfg.get("uestc") or {}
    classes = cfg.classes
    roi = tuple(u.get("roi", [0.0, 0.0, 1.0, 1.0]))
    size = cfg.input_size
    pad = int(cfg["input"]["letterbox_pad"])
    fps = float(cfg["extract"]["fps"])
    cap = int(cfg["extract"]["max_frames_per_segment"])
    quality = int(cfg["extract"]["jpeg_quality"])

    target_norm = {_norm(k): v for k, v in (u.get("target_map") or {}).items()}
    exclude_norm = {_norm(c) for c in (u.get("exclude") or [])}
    other_from_rest = bool(u.get("other_from_rest", True))

    # sanity: every mapped target must be a real output class
    for v in target_norm.values():
        if v not in classes:
            raise ValueError(f"uestc.target_map maps to '{v}' which is not in "
                             f"config classes {classes}")

    root = Path(video_root)
    if not root.exists():
        raise FileNotFoundError(
            f"UESTC video_root not found: {root}\n"
            f"Download UESTC-MMEA-CL and set `uestc.video_root` in config.yaml.")

    frames_dir = cfg.path("frames_dir")
    for c in classes:
        (frames_dir / c).mkdir(parents=True, exist_ok=True)
    cfg.path("manifests_dir").mkdir(parents=True, exist_ok=True)
    manifest_path = cfg.path("manifests_dir") / "all_frames.csv"

    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No class subfolders under {root}")

    n_written = 0
    per_label: dict[str, int] = {}
    skipped: list[str] = []
    with open(manifest_path, "a", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        if mf.tell() == 0:
            writer.writerow(["path", "label", "video_id"])

        for cdir in class_dirs:
            uestc_cls = _class_from_dir(cdir.name)
            label = _resolve_label(uestc_cls, target_norm, exclude_norm,
                                   other_from_rest)
            if label is None:
                skipped.append(uestc_cls)
                continue

            clips = sorted(p for p in cdir.iterdir()
                           if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))
            for clip in tqdm(clips, desc=f"{uestc_cls}->{label}", leave=False):
                cap_v = cv2.VideoCapture(str(clip))
                fcount = cap_v.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                vfps = cap_v.get(cv2.CAP_PROP_FPS) or 25.0
                duration = (fcount / vfps) if vfps > 0 else 0.0
                vid = clip.stem
                for t in _sample_times(duration, fps, cap):
                    cap_v.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                    ok, frame = cap_v.read()
                    if not ok or frame is None:
                        continue
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    out = roi_crop_letterbox(frame, roi, size, pad)
                    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                    fname = f"uestc_{vid}_{int(t*1000):07d}.jpg"
                    fpath = frames_dir / label / fname
                    cv2.imwrite(str(fpath), out_bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, quality])
                    writer.writerow([os.path.relpath(fpath, cfg.root), label,
                                     f"uestc_{vid}"])
                    n_written += 1
                    per_label[label] = per_label.get(label, 0) + 1
                cap_v.release()

    print(f"\nWrote {n_written} frames -> {manifest_path}")
    for lbl in classes:
        print(f"  {lbl:16s} {per_label.get(lbl, 0)}")
    if skipped:
        print(f"  (skipped classes: {', '.join(sorted(set(skipped)))})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video-root", default=None,
                    help="override uestc.video_root from config")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    cfg.ensure_dirs()
    root = args.video_root or (cfg.get("uestc") or {}).get("video_root")
    if not root:
        raise SystemExit("Set uestc.video_root in config.yaml or pass --video-root")
    extract(cfg, root)


if __name__ == "__main__":
    main()
