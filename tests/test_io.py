import numpy as np
import pytest
import SimpleITK as sitk

from ctprep import read_volume
from conftest import SPACING, synthetic_ct


def write_dicom_series(arr, folder, spacing=SPACING):
    """Write int16 HU slices as one CT series."""
    folder.mkdir(parents=True)
    uid = "1.2.826.0.1.3680043.2.1125.1.42"
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(arr.shape[0]):
        s = sitk.GetImageFromArray(arr[i].astype(np.int16))
        s.SetSpacing(spacing[:2])
        tags = {
            "0008|0060": "CT",
            "0020|000e": uid,
            "0020|0013": str(i + 1),
            "0020|0032": f"0\\0\\{i * spacing[2]}",
            "0020|0037": "1\\0\\0\\0\\1\\0",
            "0018|0050": str(spacing[2]),
        }
        for k, v in tags.items():
            s.SetMetaData(k, v)
        writer.SetFileName(str(folder / f"slice{i:03d}.dcm"))
        writer.Execute(s)


def test_reads_volume_file(case_files):
    img = read_volume(case_files / "1.img.nii.gz")
    assert img.GetSpacing() == pytest.approx(SPACING)


def test_reads_dicom_series_in_hu(tmp_path):
    arr, _ = synthetic_ct(shape=(8, 32, 32))
    write_dicom_series(arr, tmp_path / "series")
    img = read_volume(tmp_path / "series")
    out = sitk.GetArrayFromImage(img)
    assert img.GetSize() == (32, 32, 8)
    assert img.GetSpacing() == pytest.approx(SPACING)
    assert out.min() == -1000 and out.max() == arr.max()


def test_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError, match="no DICOM series"):
        read_volume(tmp_path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_volume(tmp_path / "nope.nii.gz")
