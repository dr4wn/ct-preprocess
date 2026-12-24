import numpy as np
import pytest
import SimpleITK as sitk

from ctprep import check_geometry, clip_hu, normalize, resample
from conftest import ORIGIN, to_image


def test_resample_sets_spacing_and_size(ct_pair):
    img, _ = ct_pair
    out = resample(img, (0.8, 0.8, 0.8))
    assert out.GetSpacing() == pytest.approx((0.8, 0.8, 0.8))
    assert out.GetSize() == (25, 25, 40)


def test_resample_keeps_origin_and_direction(ct_pair):
    img, _ = ct_pair
    direction = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    img.SetDirection(direction)
    out = resample(img, (0.5, 0.5, 0.5))
    assert out.GetOrigin() == pytest.approx(ORIGIN)
    assert out.GetDirection() == direction


def test_resample_preserves_physical_extent(ct_pair):
    img, _ = ct_pair
    out = resample(img, (0.5, 0.5, 0.5))
    for n_in, s_in, n_out, s_out in zip(img.GetSize(), img.GetSpacing(), out.GetSize(), out.GetSpacing()):
        assert abs(n_in * s_in - n_out * s_out) <= s_out


def test_label_resample_adds_no_new_values(ct_pair):
    _, lab = ct_pair
    out = resample(lab, (0.3, 0.3, 0.3), is_label=True)
    assert set(np.unique(sitk.GetArrayFromImage(out))) == {0, 1}
    assert out.GetPixelID() == lab.GetPixelID()


def test_image_resample_is_float32(ct_pair):
    img, _ = ct_pair
    assert resample(img, (1, 1, 1)).GetPixelID() == sitk.sitkFloat32


@pytest.mark.parametrize("spacing", [(0, 1, 1), (1, 1), (-1, 1, 1)])
def test_resample_rejects_bad_spacing(ct_pair, spacing):
    with pytest.raises(ValueError):
        resample(ct_pair[0], spacing)


def test_clip_hu_bounds(ct_pair):
    arr = sitk.GetArrayFromImage(clip_hu(ct_pair[0], -300, 1000))
    assert arr.min() == -300 and arr.max() == 1000


def test_clip_hu_rejects_inverted_window(ct_pair):
    with pytest.raises(ValueError):
        clip_hu(ct_pair[0], 500, -500)


def test_normalize_maps_window_to_unit_range(ct_pair):
    arr = sitk.GetArrayFromImage(normalize(clip_hu(ct_pair[0], -300, 1500), -300, 1500))
    assert arr.min() == pytest.approx(0.0)
    assert arr.max() <= 1.0
    # 400 HU contrast lands at (400 + 300) / 1800
    assert np.isclose(arr, 700 / 1800, atol=1e-6).any()


def test_check_geometry_passes_on_match(ct_pair):
    check_geometry(*ct_pair)


def test_check_geometry_reports_mismatch(ct_pair):
    img, lab = ct_pair
    shifted = to_image(sitk.GetArrayFromImage(lab), origin=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="origin"):
        check_geometry(img, shifted)
    cropped = lab[:, :, :10]
    with pytest.raises(ValueError, match="size"):
        check_geometry(img, cropped)
