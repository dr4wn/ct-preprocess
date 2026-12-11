import json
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
    }


def process_case(case_id: str, image_path, out_dir, cfg: Config = Config(), label_path=None) -> dict:
    """Run one case end to end and write image, optional label and metadata JSON."""
    out = Path(out_dir)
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
    write_volume(vol, out / f"{case_id}_image.nii.gz")
    meta["output"] = _geometry(vol)

    if label is not None:
        lab = resample(label, cfg.spacing, is_label=True)
        write_volume(lab, out / f"{case_id}_label.nii.gz")
        meta["label_values"] = sorted(int(v) for v in np.unique(sitk.GetArrayViewFromImage(lab)))

    (out / f"{case_id}.json").write_text(json.dumps(meta, indent=2))
    return meta
