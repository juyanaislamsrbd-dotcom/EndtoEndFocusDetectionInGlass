"""Split data/manifests/all_frames.csv into train/val/test BY VIDEO ID.

Splitting by source video (not by random frame) is essential: frames from the
same clip are near-duplicates, so letting them straddle splits leaks data and
inflates accuracy. All frames of a given video go to exactly one split.

Usage: python -m src.data.build_splits
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd

from ..config import Config


def _bucket(video_id: str, seed: int) -> float:
    """Deterministic [0,1) hash per video id (stable across runs)."""
    h = hashlib.md5(f"{seed}:{video_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def build(cfg: Config) -> None:
    man_dir = cfg.path("manifests_dir")
    df = pd.read_csv(man_dir / "all_frames.csv")
    val_frac = float(cfg["split"]["val_frac"])
    test_frac = float(cfg["split"]["test_frac"])
    seed = int(cfg["train"]["seed"])

    def assign(vid: str) -> str:
        b = _bucket(vid, seed)
        if b < test_frac:
            return "test"
        if b < test_frac + val_frac:
            return "val"
        return "train"

    df["split"] = df["video_id"].map(assign)
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split][["path", "label"]]
        sub.to_csv(man_dir / f"{split}.csv", index=False)
        print(f"{split:5s}: {len(sub):6d} frames, "
              f"{df[df['split']==split]['video_id'].nunique()} videos")

    print("\nclass distribution (all):")
    print(df["label"].value_counts().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    build(Config.load(args.config))


if __name__ == "__main__":
    main()
