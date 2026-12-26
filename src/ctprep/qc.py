"""Dataset QC report and output-integrity gate for a ctprep output dir."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .transforms import check_geometry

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


def _error_summary(error: Exception) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[0] if lines else type(error).__name__


def _read_nifti(path: Path, case_id: str, kind: str, issues: list[str]):
    if not path.is_file():
        issues.append(f"{case_id}: missing {kind} {path.name}")
        return None
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        values = np.asanyarray(nib.load(path).dataobj)
        if tuple(values.shape) != tuple(reader.GetSize()):
            issues.append(
                f"{case_id}: {kind} payload shape {list(values.shape)} "
                f"!= header size {list(reader.GetSize())}"
            )
        return reader, values
    except Exception as error:
        issues.append(f"{case_id}: unreadable {kind} {path.name}: {_error_summary(error)}")
        return None


def _check_recorded_geometry(case_id: str, image, recorded, issues: list[str]) -> None:
    if not isinstance(recorded, dict):
        issues.append(f"{case_id}: metadata has no output geometry")
        return
    actual = {
        "size": tuple(image.GetSize()),
        "spacing_mm": tuple(image.GetSpacing()),
        "origin_mm": tuple(image.GetOrigin()),
        "direction": tuple(image.GetDirection()),
    }
    for name, value in actual.items():
        expected = recorded.get(name)
        if not isinstance(expected, list) or len(expected) != len(value):
            issues.append(f"{case_id}: metadata output {name} is missing or invalid")
            continue
        try:
            matches = tuple(expected) == value if name == "size" else np.allclose(expected, value, rtol=0, atol=1e-3)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            issues.append(f"{case_id}: image {name} {list(value)} != metadata {expected}")


def _check_image_values(case_id: str, values, meta: dict, issues: list[str]) -> None:
    finite = np.isfinite(values)
    all_finite = bool(finite.all())
    if all_finite:
        finite_values = values
    else:
        finite_count = int(finite.sum())
        issues.append(f"{case_id}: image contains {values.size - finite_count} non-finite voxels")
        if finite_count == 0:
            return
        finite_values = values[finite]
    lo, hi = float(finite_values.min()), float(finite_values.max())
    config = meta.get("config")
    if not isinstance(config, dict) or not isinstance(config.get("normalize"), bool):
        issues.append(f"{case_id}: metadata config cannot define the expected image range")
        return
    if config["normalize"]:
        expected_lo, expected_hi = 0.0, 1.0
    else:
        window = config.get("hu_window")
        if not isinstance(window, list) or len(window) != 2:
            issues.append(f"{case_id}: metadata HU window is missing or invalid")
            return
        try:
            expected_lo, expected_hi = (float(x) for x in window)
        except (TypeError, ValueError):
            issues.append(f"{case_id}: metadata HU window is missing or invalid")
            return
    if lo < expected_lo - 1e-5 or hi > expected_hi + 1e-5:
        issues.append(
            f"{case_id}: image range [{lo:.6g}, {hi:.6g}] is outside "
            f"[{expected_lo:.6g}, {expected_hi:.6g}]"
        )


def _display_values(values) -> list[int | float]:
    return [int(value) if float(value).is_integer() else float(value) for value in values]


def _check_label_values(case_id: str, values, meta: dict, issues: list[str]) -> None:
    finite = np.isfinite(values)
    all_finite = bool(finite.all())
    if all_finite:
        finite_values = values
    else:
        finite_count = int(finite.sum())
        issues.append(f"{case_id}: label contains {values.size - finite_count} non-finite voxels")
        finite_values = values[finite]
    actual = np.unique(finite_values)
    bad = actual[(actual != 0) & (actual != 1)]
    if bad.size:
        issues.append(f"{case_id}: label has non-binary values {_display_values(bad[:10])}")
    if not np.any(finite_values != 0):
        issues.append(f"{case_id}: label has no foreground voxels")
    recorded = meta.get("label_values")
    displayed = _display_values(actual)
    if recorded is not None and recorded != displayed:
        issues.append(f"{case_id}: label values {displayed} != metadata {recorded}")


def _stale_files(out: Path, rows, metas) -> list[str]:
    expected = set()
    for row in rows:
        if row.get("status") != "ok":
            continue
        case_id = row.get("case_id", "")
        expected.update({f"{case_id}_image.nii.gz", f"{case_id}.json"})
        meta = metas.get(case_id)
        if isinstance(meta, dict) and (meta.get("source_label") is not None or "label_values" in meta):
            expected.add(f"{case_id}_label.nii.gz")
        elif not isinstance(meta, dict) and (out / f"{case_id}_label.nii.gz").is_file():
            # Metadata already has an integrity error, so label intent is unknown.
            expected.add(f"{case_id}_label.nii.gz")

    artifacts = set()
    for pattern in ("*_image.nii.gz", "*_label.nii.gz", "*.json"):
        artifacts.update(path for path in out.glob(pattern) if path.is_file())
    issues = [
        f"stale file {path.name}: not part of the current successful manifest"
        for path in sorted(artifacts)
        if path.name not in expected
    ]
    issues += [f"stale staging path {path.name}" for path in sorted(out.glob(".ctprep-*"))]
    return issues


def _audit_outputs(out: Path, rows, metas, issues: list[str]) -> None:
    for row in rows:
        if row.get("status") != "ok":
            continue
        case_id = row.get("case_id", "")
        meta = metas.get(case_id)
        if not isinstance(meta, dict):
            continue
        image_output = _read_nifti(out / f"{case_id}_image.nii.gz", case_id, "image", issues)
        if image_output is None:
            continue
        image, image_values = image_output
        if image.GetDimension() != 3:
            issues.append(f"{case_id}: image is {image.GetDimension()}D, expected 3D")
        _check_recorded_geometry(case_id, image, meta.get("output"), issues)
        _check_image_values(case_id, image_values, meta, issues)

        expects_label = meta.get("source_label") is not None or "label_values" in meta
        if not expects_label:
            continue
        label_output = _read_nifti(out / f"{case_id}_label.nii.gz", case_id, "label", issues)
        if label_output is None:
            continue
        label, label_values = label_output
        if label.GetDimension() != 3:
            issues.append(f"{case_id}: label is {label.GetDimension()}D, expected 3D")
        try:
            check_geometry(image, label)
        except ValueError as error:
            issues.append(f"{case_id}: {_error_summary(error)}")
        _check_label_values(case_id, label_values, meta, issues)


def _build_report(out_dir, z: float = 3.5) -> tuple[str, bool]:
    out = Path(out_dir)
    try:
        with open(out / "manifest.csv", newline="") as f:
            rows = list(csv.DictReader(f, strict=True))
    except (OSError, UnicodeError, csv.Error) as error:
        return f"output integrity:\n  unreadable manifest.csv: {_error_summary(error)}", False
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    failed = [row for row in rows if row.get("status") != "ok"]
    issues = []
    if not rows:
        issues.append("manifest.csv contains no cases")
    case_ids = [row.get("case_id", "") for row in rows]
    if any(not case_id for case_id in case_ids):
        issues.append("manifest contains an empty case_id")
    duplicates = sorted(case_id for case_id, count in Counter(case_ids).items() if case_id and count > 1)
    if duplicates:
        issues.append(f"manifest contains duplicate case IDs: {duplicates[:5]}")

    metas = {}
    for row in ok_rows:
        case_id = row.get("case_id", "")
        path = out / f"{case_id}.json"
        if not path.is_file():
            issues.append(f"{case_id}: missing metadata {path.name}")
            continue
        try:
            meta = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            issues.append(f"{case_id}: unreadable metadata {path.name}: {_error_summary(error)}")
            continue
        if not isinstance(meta, dict):
            issues.append(f"{case_id}: metadata {path.name} is not a JSON object")
            continue
        if meta.get("case_id") != case_id:
            issues.append(f"{case_id}: metadata case_id is {meta.get('case_id')!r}")
        metas[case_id] = meta

    _audit_outputs(out, rows, metas, issues)
    issues.extend(_stale_files(out, rows, metas))

    lines = [f"cases: {len(ok_rows)} ok, {len(failed)} failed"]
    lines += [f"  failed {row.get('case_id', '')}: {row.get('error', '')}" for row in failed]

    table = {name: {} for name in METRICS}
    for case_id, meta in metas.items():
        try:
            values = {name: float(get(meta)) for name, get in METRICS.items()}
        except (KeyError, TypeError, ValueError) as error:
            issues.append(f"{case_id}: metadata cannot provide QC metrics: {_error_summary(error)}")
            continue
        if not all(np.isfinite(value) for value in values.values()):
            issues.append(f"{case_id}: metadata QC metrics contain non-finite values")
            continue
        for name, value in values.items():
            table[name][case_id] = value
    if any(table.values()):
        lines.append(f"\n{'metric':<18}{'min':>10}{'p5':>10}{'median':>10}{'p95':>10}{'max':>10}")
        for name, values in table.items():
            q = np.percentile(list(values.values()), [0, 5, 50, 95, 100])
            lines.append(f"{name:<18}" + "".join(f"{value:>10.4g}" for value in q))

    lines.append(f"\noutliers (modified z-score > {z}):")
    flagged = [
        (name, case_id, values[case_id])
        for name, values in table.items()
        if values
        for case_id in robust_outliers(values, z)
    ]
    lines += [f"  {case_id}: {name} = {value:.4g}" for name, case_id, value in flagged] or ["  none"]

    lines.append("\noutput integrity:")
    lines += [f"  {issue}" for issue in issues] or ["  all ok"]
    return "\n".join(lines), not failed and not issues


def report(out_dir, z: float = 3.5) -> str:
    return _build_report(out_dir, z)[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctprep-qc", description="Dataset statistics and output-integrity checks")
    ap.add_argument("out_dir", type=Path, help="ctprep output dir holding manifest.csv")
    ap.add_argument("--z", type=float, default=3.5, help="modified z-score cutoff for outliers")
    args = ap.parse_args(argv)
    text, valid = _build_report(args.out_dir, args.z)
    print(text)
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
