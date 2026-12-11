from collections.abc import Sequence

import SimpleITK as sitk

AIR_HU = -1024.0


def resample(img: sitk.Image, spacing: Sequence[float], is_label: bool = False) -> sitk.Image:
    """Resample to target spacing in mm, keeping origin and direction.

    Images use linear interpolation in float32; labels use nearest neighbor
    so no new label values appear.
    """
    if len(spacing) != img.GetDimension():
        raise ValueError(f"spacing has {len(spacing)} values, image has {img.GetDimension()} dims")
    if any(s <= 0 for s in spacing):
        raise ValueError(f"spacing must be positive, got {tuple(spacing)}")

    size = [
        max(1, round(n * old / new))
        for n, old, new in zip(img.GetSize(), img.GetSpacing(), spacing)
    ]
    if is_label:
        interp, fill, pixel = sitk.sitkNearestNeighbor, 0, img.GetPixelID()
    else:
        img = sitk.Cast(img, sitk.sitkFloat32)
        interp, fill, pixel = sitk.sitkLinear, AIR_HU, sitk.sitkFloat32

    return sitk.Resample(
        img,
        size,
        sitk.Transform(),
        interp,
        img.GetOrigin(),
        tuple(float(s) for s in spacing),
        img.GetDirection(),
        fill,
        pixel,
    )


def clip_hu(img: sitk.Image, lo: float, hi: float) -> sitk.Image:
    if lo >= hi:
        raise ValueError(f"HU window low ({lo}) must be below high ({hi})")
    return sitk.Clamp(sitk.Cast(img, sitk.sitkFloat32), sitk.sitkFloat32, lo, hi)


def normalize(img: sitk.Image, lo: float, hi: float) -> sitk.Image:
    """Map [lo, hi] HU to [0, 1]; expects input already clipped."""
    return (sitk.Cast(img, sitk.sitkFloat32) - lo) / (hi - lo)


def check_geometry(img: sitk.Image, label: sitk.Image, tol: float = 1e-3) -> None:
    """Raise if image and label do not share one voxel grid."""
    problems = []
    if img.GetSize() != label.GetSize():
        problems.append(f"size {img.GetSize()} vs {label.GetSize()}")
    for name in ("Spacing", "Origin", "Direction"):
        a = getattr(img, f"Get{name}")()
        b = getattr(label, f"Get{name}")()
        if any(abs(x - y) > tol for x, y in zip(a, b)):
            problems.append(f"{name.lower()} {a} vs {b}")
    if problems:
        raise ValueError("image/label geometry mismatch: " + "; ".join(problems))
