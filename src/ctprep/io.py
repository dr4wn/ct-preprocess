from pathlib import Path

import SimpleITK as sitk

VOLUME_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")


def is_volume_file(path: Path) -> bool:
    return path.is_file() and path.name.lower().endswith(VOLUME_SUFFIXES)


def read_volume(path) -> sitk.Image:
    """Read a DICOM series directory or a single volume file.

    DICOM rescale slope/intercept is applied on read, so voxels are in HU.
    """
    p = Path(path)
    if p.is_dir():
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesIDs(str(p))
        if not series:
            raise ValueError(f"no DICOM series found in {p}")
        if len(series) > 1:
            raise ValueError(f"{len(series)} DICOM series in {p}; pass one series per directory")
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(p), series[0]))
        return reader.Execute()
    if not p.exists():
        raise FileNotFoundError(p)
    return sitk.ReadImage(str(p))


def write_volume(img: sitk.Image, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(p), useCompression=True)
