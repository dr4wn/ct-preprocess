"""Synthetic coronary CTA phantoms named like ImageCAS (<n>.img.nii.gz, <n>.label.nii.gz).

Noisy soft tissue, a contrast-filled chamber that is not labeled (like the
ventricles in ImageCAS) and 2-3 labeled curved vessels at similar HU, so a
model has to use shape, not intensity alone.

    python tests/phantom.py data/phantoms 12
"""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def phantom(seed: int, n: int = 72, spacing: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Return int16 HU and uint8 label arrays (z, y, x) on an isotropic n^3 grid."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices((n, n, n)) * spacing
    ext = n * spacing
    arr = rng.normal(40, 25, (n, n, n))
    lab = np.zeros((n, n, n), np.uint8)

    c = ext * rng.uniform(0.35, 0.65, 3)
    chamber = (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 < (0.18 * ext) ** 2
    arr[chamber] = rng.normal(380, 25, chamber.sum())

    for _ in range(rng.integers(2, 4)):
        # tube winding along z, then rotated onto a random axis
        a, b = ext * rng.uniform(0.2, 0.8, 2)
        amp, freq, phase = rng.uniform(3, 8), rng.uniform(0.05, 0.15), rng.uniform(0, 2 * np.pi)
        cy, cx = a + amp * np.sin(freq * z + phase), b + amp * np.cos(freq * z + phase)
        tube = (y - cy) ** 2 + (x - cx) ** 2 < rng.uniform(1.2, 2.5) ** 2
        tube = np.transpose(tube, rng.permutation(3))
        arr[tube] = rng.normal(rng.uniform(330, 450), 25, tube.sum())
        lab |= tube
    return arr.astype(np.int16), lab


def write_case(folder: Path, case_id: str, arr, lab, spacing: float = 0.7) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for data, suffix in ((arr, "img"), (lab, "label")):
        img = sitk.GetImageFromArray(data)
        img.SetSpacing((spacing,) * 3)
        # itk writes a .hdr/.img pair for names containing .img, so write then rename
        tmp = folder / f"{case_id}.tmp.nii.gz"
        sitk.WriteImage(img, str(tmp), useCompression=True)
        tmp.rename(folder / f"{case_id}.{suffix}.nii.gz")


if __name__ == "__main__":
    out, count = Path(sys.argv[1]), int(sys.argv[2])
    for i in range(1, count + 1):
        write_case(out, str(i), *phantom(i))
    print(f"wrote {count} cases to {out}")
