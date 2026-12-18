"""Dataset QC report from a ctprep output dir (manifest.csv plus per-case JSON)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

METRICS = {
    "spacing_x_mm": lambda m: m["input"]["spacing_mm"][0],
    "spacing_y_mm": lambda m: m["input"]["spacing_mm"][1],
    "spacing_z_mm": lambda m: m["input"]["spacing_mm"][2],
    "slices": lambda m: m["input"]["size"][2],
    "hu_min": lambda m: m["hu_min"],
    "hu_max": lambda m: m["hu_max"],
    "clipped_fraction": lambda m: m["clipped_fraction"],
}


def robust_outliers(values: dict[str, float], z: float = 3.5) -> list[str]:
    """Case IDs whose modified z-score (median/MAD) exceeds z."""
    v = np.array(list(values.values()), dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad == 0:
        # most cases share one value, so anything else stands out
        return [c for c, x in values.items() if not np.isclose(x, med)]
    return [c for c, x in values.items() if abs(0.6745 * (x - med) / mad) > z]


def report(out_dir, z: float = 3.5) -> str:
    out = Path(out_dir)
    with open(out / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    failed = [r for r in rows if r["status"] != "ok"]
    metas = {r["case_id"]: json.loads((out / f"{r['case_id']}.json").read_text()) for r in rows if r["status"] == "ok"}

    lines = [f"cases: {len(metas)} ok, {len(failed)} failed"]
    lines += [f"  failed {r['case_id']}: {r['error']}" for r in failed]
    if not metas:
        return "\n".join(lines)

    # shortcut: hu distribution is across per-case min/max/clipped fraction from the json, not voxel histograms
    table = {name: {c: float(get(m)) for c, m in metas.items()} for name, get in METRICS.items()}
    lines.append(f"\n{'metric':<18}{'min':>10}{'p5':>10}{'median':>10}{'p95':>10}{'max':>10}")
    for name, vals in table.items():
        q = np.percentile(list(vals.values()), [0, 5, 50, 95, 100])
        lines.append(f"{name:<18}" + "".join(f"{x:>10.4g}" for x in q))

    lines.append(f"\noutliers (modified z-score > {z}):")
    flagged = [(name, c, vals[c]) for name, vals in table.items() for c in robust_outliers(vals, z)]
    lines += [f"  {c}: {name} = {x:.4g}" for name, c, x in flagged] or ["  none"]

    lines.append("\nlabel check (expect values [0, 1]):")
    bad = [(c, m.get("label_values")) for c, m in metas.items() if m.get("label_values") != [0, 1]]
    lines += [f"  {c}: {'no label' if v is None else f'values {v}'}" for c, v in bad] or ["  all ok"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctprep-qc", description="Spacing/HU distributions and outlier cases")
    ap.add_argument("out_dir", type=Path, help="ctprep output dir holding manifest.csv")
    ap.add_argument("--z", type=float, default=3.5, help="modified z-score cutoff for outliers")
    args = ap.parse_args(argv)
    print(report(args.out_dir, args.z))
    return 0


if __name__ == "__main__":
    sys.exit(main())
