"""Before/after slice figure for one processed case.

Picks the axial slice with the most label voxels (or the volume center),
finds the same physical location in the original and processed volumes,
and draws them side by side with label contours.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .io import read_volume


def focus_point(img: sitk.Image, label: sitk.Image | None) -> tuple[float, ...]:
    """Physical point at center of densest label slice, else volume center."""
    if label is not None:
        arr = sitk.GetArrayFromImage(label)
        if arr.any():
            z = int(np.argmax(arr.reshape(arr.shape[0], -1).sum(1)))
            ys, xs = np.nonzero(arr[z])
            return label.TransformContinuousIndexToPhysicalPoint((float(xs.mean()), float(ys.mean()), float(z)))
    center = [(n - 1) / 2 for n in img.GetSize()]
    return img.TransformContinuousIndexToPhysicalPoint(center)


def axial_slice(img: sitk.Image, point) -> np.ndarray:
    k = img.TransformPhysicalPointToIndex(point)[2]
    k = min(max(k, 0), img.GetSize()[2] - 1)
    return sitk.GetArrayFromImage(img[:, :, k])


def _describe(img: sitk.Image) -> str:
    size = "×".join(str(n) for n in img.GetSize())
    sp = "×".join(f"{s:.2f}" for s in img.GetSpacing())
    return f"{size} voxels, {sp} mm"


def make_figure(original, processed, out_png, label=None, processed_label=None,
                hu_window=(-300.0, 1500.0), *, normalized=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, proc = read_volume(original), read_volume(processed)
    lab = read_volume(label) if label else None
    plab = read_volume(processed_label) if processed_label else None
    point = focus_point(proc, plab)

    panels = [
        ("Before (HU)", img, lab, hu_window),
        ("After (normalized)" if normalized else "After (HU)", proc, plab,
         (0.0, 1.0) if normalized else hu_window),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), constrained_layout=True)
    for ax, (title, vol, mask, window) in zip(axes, panels):
        sl = axial_slice(vol, point)
        sx, sy = vol.GetSpacing()[:2]
        vmin, vmax = window
        im = ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, aspect=sy / sx, interpolation="nearest")
        if mask is not None:
            ax.contour(axial_slice(mask, point) > 0, levels=[0.5], colors="#e4572e", linewidths=0.8)
        ax.set_title(f"{title}\n{_describe(vol)}", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.8)
    z_mm = point[2]
    fig.suptitle(f"Axial slice at z = {z_mm:.1f} mm", fontsize=11)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctprep-preview", description="Before/after slice figure for one case")
    ap.add_argument("original", help="original scan (file or DICOM dir)")
    ap.add_argument("out_dir", type=Path, help="ctprep output dir holding <case>_image.nii.gz")
    ap.add_argument("case_id")
    ap.add_argument("--label", help="original label, for the contour on the before panel")
    ap.add_argument("--png", type=Path, help="output path; default docs/<case>_preview.png")
    args = ap.parse_args(argv)

    proc = args.out_dir / f"{args.case_id}_image.nii.gz"
    plab = args.out_dir / f"{args.case_id}_label.nii.gz"
    meta_path = args.out_dir / f"{args.case_id}.json"
    config = {"hu_window": (-300.0, 1500.0)}
    if meta_path.exists():
        config = json.loads(meta_path.read_text())["config"]
    png = args.png or Path("docs") / f"{args.case_id}_preview.png"
    make_figure(args.original, proc, png, args.label, plab if plab.exists() else None,
                tuple(config["hu_window"]), normalized=config.get("normalize", True))
    print(png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
