import pytest
import SimpleITK as sitk

pytest.importorskip("matplotlib")

from ctprep import Config, process_case
from ctprep.preview import focus_point, main, make_figure


def test_focus_point_lands_inside_label(ct_pair):
    img, lab = ct_pair
    idx = lab.TransformPhysicalPointToIndex(focus_point(img, lab))
    assert lab[idx] == 1


def test_focus_point_without_label_is_center(ct_pair):
    img, _ = ct_pair
    idx = img.TransformPhysicalPointToIndex(focus_point(img, None))
    assert all(abs(i - (n - 1) / 2) <= 1 for i, n in zip(idx, img.GetSize()))


@pytest.mark.parametrize("panel", ["original", "processed"])
@pytest.mark.parametrize("field", ["origin", "size", "spacing", "direction"])
def test_preview_rejects_misaligned_contour(case_files, tmp_path, panel, field):
    scan = case_files / "1.img.nii.gz"
    label = case_files / "1.label.nii.gz"
    mask = sitk.ReadImage(str(label))
    if field == "origin":
        x, y, z = mask.GetOrigin()
        mask.SetOrigin((x + 5, y, z))
    elif field == "size":
        mask = mask[:-1, :, :]
    elif field == "spacing":
        x, y, z = mask.GetSpacing()
        mask.SetSpacing((2 * x, y, z))
    elif field == "direction":
        mask.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    wrong = tmp_path / "misaligned.nii.gz"
    sitk.WriteImage(mask, str(wrong))
    png = tmp_path / "preview.png"
    before, after = (wrong, label) if panel == "original" else (label, wrong)
    with pytest.raises(ValueError, match=rf"{panel}.*geometry mismatch.*{field}"):
        make_figure(scan, scan, png, before, after)
    assert not png.exists()


def test_preview_writes_png(case_files, tmp_path):
    out = tmp_path / "out"
    process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")
    png = tmp_path / "preview.png"
    code = main([str(case_files / "1.img.nii.gz"), str(out), "1", "--label", str(case_files / "1.label.nii.gz"), "--png", str(png)])
    assert code == 0
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
