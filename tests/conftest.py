import numpy as np
import pytest
import SimpleITK as sitk

SPACING = (0.4, 0.4, 0.8)
ORIGIN = (-10.0, 20.0, 5.0)


def synthetic_ct(shape=(40, 50, 50)):
    """Air background, 400 HU contrast sphere, 1200 HU calcium blob; arrays are z, y, x."""
    z, y, x = np.indices(shape)
    c = np.array(shape) / 2
    r = np.sqrt(((z - c[0]) * SPACING[2]) ** 2 + ((y - c[1]) * SPACING[1]) ** 2 + ((x - c[2]) * SPACING[0]) ** 2)
    arr = np.full(shape, -1000, np.int16)
    arr[r < 6] = 400
    arr[(r < 1.5)] = 1200
    lab = (r < 6).astype(np.uint8)
    return arr, lab


def to_image(arr, spacing=SPACING, origin=ORIGIN):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


@pytest.fixture
def ct_pair():
    arr, lab = synthetic_ct()
    return to_image(arr), to_image(lab)


@pytest.fixture
def case_files(tmp_path, ct_pair):
    img, lab = ct_pair
    d = tmp_path / "data"
    d.mkdir()
    # img/label naming; itk writes a .hdr/.img pair for names containing .img, so write then rename
    for vol, name in ((img, "1.img.nii.gz"), (lab, "1.label.nii.gz")):
        sitk.WriteImage(vol, str(d / "tmp.nii.gz"))
        (d / "tmp.nii.gz").rename(d / name)
    return d
