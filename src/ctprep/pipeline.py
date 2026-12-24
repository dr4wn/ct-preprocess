import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .io import read_volume, write_volume
from .transforms import check_geometry, clip_hu, normalize, resample


@dataclass(frozen=True)
class Config:
    spacing: tuple[float, float, float] = (0.5, 0.5, 0.5)
    # wide enough to keep dense calcium, which runs past 1000 HU
    hu_window: tuple[float, float] = (-300.0, 1500.0)
    normalize: bool = True


def _geometry(img: sitk.Image) -> dict:
    return {
        "size": list(img.GetSize()),
        "spacing_mm": [round(s, 4) for s in img.GetSpacing()],
        "origin_mm": [round(o, 4) for o in img.GetOrigin()],
        "direction": [round(d, 6) for d in img.GetDirection()],
    }


def _commit_case_outputs(staged: Path, out: Path, case_id: str, has_label: bool) -> None:
    """Replace one case's outputs together and restore the old set on failure."""
    names = [f"{case_id}_image.nii.gz", f"{case_id}.json"]
    if has_label:
        names.insert(1, f"{case_id}_label.nii.gz")
    missing = [name for name in names if not (staged / name).is_file()]
    if missing:
        raise RuntimeError(f"staged case is incomplete: {missing}")

    # Include the label even when this run has none so a prior label is retired.
    targets = [
        out / f"{case_id}_image.nii.gz",
        out / f"{case_id}_label.nii.gz",
        out / f"{case_id}.json",
    ]
    backup_dir = staged / ".previous"
    backup_dir.mkdir()
    moved_old: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for target in targets:
            if target.exists():
                backup = backup_dir / target.name
                os.replace(target, backup)
                moved_old.append((target, backup))
        for name in names:
            target = out / name
            os.replace(staged / name, target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            target.unlink(missing_ok=True)
        for target, backup in reversed(moved_old):
            os.replace(backup, target)
        raise


def process_case(case_id: str, image_path, out_dir, cfg: Config = Config(), label_path=None) -> dict:
    """Run one case and replace its image, optional label and metadata as a set."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = read_volume(image_path)
    label = read_volume(label_path) if label_path else None
    if label is not None:
        check_geometry(img, label)

    raw = sitk.GetArrayViewFromImage(img)
    lo, hi = cfg.hu_window
    meta = {
        "case_id": case_id,
        "source_image": str(image_path),
        "source_label": str(label_path) if label_path else None,
        "config": {"spacing": list(cfg.spacing), "hu_window": list(cfg.hu_window), "normalize": cfg.normalize},
        "input": _geometry(img),
        "hu_min": float(raw.min()),
        "hu_max": float(raw.max()),
        "clipped_fraction": float(np.mean((raw < lo) | (raw > hi))),
    }

    vol = clip_hu(resample(img, cfg.spacing), lo, hi)
    if cfg.normalize:
        vol = normalize(vol, lo, hi)
    meta["output"] = _geometry(vol)

    if label is not None:
        lab = resample(label, cfg.spacing, is_label=True)
        meta["label_values"] = sorted(int(v) for v in np.unique(sitk.GetArrayViewFromImage(lab)))

    # Stage the complete case on the output filesystem before touching old files.
    with tempfile.TemporaryDirectory(prefix=".ctprep-", dir=out) as tmp:
        staged = Path(tmp)
        write_volume(vol, staged / f"{case_id}_image.nii.gz")
        if label is not None:
            write_volume(lab, staged / f"{case_id}_label.nii.gz")
        (staged / f"{case_id}.json").write_text(json.dumps(meta, indent=2))
        _commit_case_outputs(staged, out, case_id, label is not None)
    return meta
