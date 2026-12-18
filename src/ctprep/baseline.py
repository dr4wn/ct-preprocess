"""Core-only helpers for the segmentation baseline: case list, split, Dice.

Kept free of torch so they run and get tested without the train extra.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np


def labeled_cases(out_dir) -> list[str]:
    """Case IDs that ctprep processed ok and that have a label volume."""
    out = Path(out_dir)
    with open(out / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["case_id"] for r in rows if r["status"] == "ok" and (out / f"{r['case_id']}_label.nii.gz").exists()]


def load_or_make_split(path, cases, val_fraction: float = 0.2, seed: int = 0) -> dict:
    """Reuse the split file if it exists, else shuffle case IDs with the seed and write it."""
    p = Path(path)
    if p.exists():
        split = json.loads(p.read_text())
        missing = set(split["train"] + split["val"]) - set(cases)
        if missing:
            raise ValueError(f"split file lists cases missing from the output dir: {sorted(missing)[:5]}")
        return split
    if len(cases) < 2:
        raise ValueError(f"need at least 2 labeled cases to split, found {len(cases)}")
    order = sorted(cases)
    random.Random(seed).shuffle(order)
    n_val = min(len(order) - 1, max(1, round(len(order) * val_fraction)))
    split = {"seed": seed, "val_fraction": val_fraction, "train": sorted(order[n_val:]), "val": sorted(order[:n_val])}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(split, indent=2))
    return split


def dice(pred, target) -> float:
    """Dice of two binary masks; 1.0 when both are empty."""
    a, b = np.asarray(pred) > 0, np.asarray(target) > 0
    denom = int(a.sum() + b.sum())
    return 1.0 if denom == 0 else 2.0 * int(np.logical_and(a, b).sum()) / denom
