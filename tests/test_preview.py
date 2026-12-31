import pytest
import SimpleITK as sitk

pytest.importorskip("matplotlib")

from ctprep import Config, process_case
from ctprep.preview import focus_point, main


def test_focus_point_lands_inside_label(ct_pair):
    img, lab = ct_pair
    idx = lab.TransformPhysicalPointToIndex(focus_point(img, lab))
    assert lab[idx] == 1


def test_focus_point_without_label_is_center(ct_pair):
    img, _ = ct_pair
    idx = img.TransformPhysicalPointToIndex(focus_point(img, None))
    assert all(abs(i - (n - 1) / 2) <= 1 for i, n in zip(idx, img.GetSize()))


def test_preview_writes_png(case_files, tmp_path):
    out = tmp_path / "out"
    process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")
    png = tmp_path / "preview.png"
    code = main([str(case_files / "1.img.nii.gz"), str(out), "1", "--label", str(case_files / "1.label.nii.gz"), "--png", str(png)])
    assert code == 0
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("normalize", [True, False])
def test_preview_uses_saved_intensity_scale(case_files, tmp_path, monkeypatch, normalize):
    from matplotlib.figure import Figure

    original = case_files / "1.img.nii.gz"
    out = tmp_path / "out"
    window = (-100, 800)
    process_case("1", original, out, Config(hu_window=window, normalize=normalize))
    panels = []

    def capture(fig, *args, **kwargs):
        for ax in fig.axes[:2]:
            panels.append((ax.get_title().splitlines()[0], ax.images[0].get_clim()))

    monkeypatch.setattr(Figure, "savefig", capture)
    assert main([str(original), str(out), "1", "--png", str(tmp_path / "preview.png")]) == 0
    assert panels[0] == ("Before (HU)", window)
    expected = ("After (normalized)", (0, 1)) if normalize else ("After (HU)", window)
    assert panels[1] == expected
