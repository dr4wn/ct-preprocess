import csv
import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ctprep import Config, process_case
from ctprep.cli import case_id, main
from ctprep import pipeline


def test_process_case_writes_outputs(case_files, tmp_path):
    out = tmp_path / "out"
    meta = process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")

    img = sitk.ReadImage(str(out / "1_image.nii.gz"))
    lab = sitk.ReadImage(str(out / "1_label.nii.gz"))
    assert img.GetSpacing() == pytest.approx((0.5, 0.5, 0.5))
    assert img.GetSize() == lab.GetSize()
    arr = sitk.GetArrayFromImage(img)
    assert 0.0 <= arr.min() and arr.max() <= 1.0

    saved = json.loads((out / "1.json").read_text())
    assert saved == meta
    assert saved["hu_min"] == -1000 and saved["hu_max"] == 1200
    assert saved["label_values"] == [0, 1]
    assert saved["output"]["direction"] == list(img.GetDirection())
    assert 0 < saved["clipped_fraction"] < 1


def test_no_normalize_keeps_hu(case_files, tmp_path):
    out = tmp_path / "out"
    process_case("1", case_files / "1.img.nii.gz", out, Config(normalize=False))
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "1_image.nii.gz")))
    assert arr.min() == -300 and np.isclose(arr.max(), 1200, atol=1)


def test_process_case_rejects_misaligned_label(case_files, tmp_path):
    lab = sitk.ReadImage(str(case_files / "1.label.nii.gz"))
    lab.SetOrigin((0.0, 0.0, 0.0))
    bad = tmp_path / "bad.nii.gz"
    sitk.WriteImage(lab, str(bad))
    with pytest.raises(ValueError, match="geometry"):
        process_case("1", case_files / "1.img.nii.gz", tmp_path / "out", Config(), bad)
    assert not (tmp_path / "out" / "1.json").exists()


def test_process_case_removes_stale_label(case_files, tmp_path):
    out = tmp_path / "out"
    process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")
    assert (out / "1_label.nii.gz").exists()

    meta = process_case("1", case_files / "1.img.nii.gz", out, Config())

    assert not (out / "1_label.nii.gz").exists()
    assert "label_values" not in meta
    assert "label_values" not in json.loads((out / "1.json").read_text())


def test_process_case_leaves_no_partial_outputs_when_staging_fails(case_files, tmp_path, monkeypatch):
    out = tmp_path / "out"
    real_write = pipeline.write_volume

    def fail_on_label(img, path):
        if str(path).endswith("_label.nii.gz"):
            raise OSError("simulated label write failure")
        real_write(img, path)

    monkeypatch.setattr(pipeline, "write_volume", fail_on_label)
    with pytest.raises(OSError, match="simulated"):
        process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")

    assert not list(out.glob("1*"))
    assert not list(out.glob(".ctprep-*"))


def test_process_case_restores_previous_outputs_when_commit_fails(case_files, tmp_path, monkeypatch):
    out = tmp_path / "out"
    process_case("1", case_files / "1.img.nii.gz", out, Config(), case_files / "1.label.nii.gz")
    paths = [out / "1_image.nii.gz", out / "1_label.nii.gz", out / "1.json"]
    before = {path.name: path.read_bytes() for path in paths}
    real_replace = pipeline.os.replace

    def fail_on_new_metadata(src, dst):
        source = Path(src)
        if source.name == "1.json" and source.parent.name.startswith(".ctprep-"):
            raise OSError("simulated commit failure")
        real_replace(src, dst)

    monkeypatch.setattr(pipeline.os, "replace", fail_on_new_metadata)
    with pytest.raises(OSError, match="simulated"):
        process_case("1", case_files / "1.img.nii.gz", out, Config(normalize=False))

    assert {path.name: path.read_bytes() for path in paths} == before
    assert not list(out.glob(".ctprep-*"))


@pytest.mark.parametrize(
    "name,pattern,expected",
    [
        ("12.img.nii.gz", "*.img.nii.gz", "12"),
        ("Normal_3.nrrd", None, "Normal_3"),
        ("case7.nii", None, "case7"),
        ("series_dir", None, "series_dir"),
    ],
)
def test_case_id(tmp_path, name, pattern, expected):
    assert case_id(tmp_path / name, pattern) == expected


def test_cli_batch_continues_after_bad_case(case_files, tmp_path):
    (case_files / "2.img.nii.gz").write_bytes(b"not a volume")
    out = tmp_path / "out"
    code = main([
        str(case_files), str(out),
        "--image-pattern", "*.img.nii.gz",
        "--labels", str(case_files), "--label-pattern", "*.label.nii.gz",
    ])
    assert code == 1
    rows = {r["case_id"]: r for r in csv.DictReader(open(out / "manifest.csv"))}
    assert rows["1"]["status"] == "ok"
    assert rows["2"]["status"] == "failed"
    assert (out / "1_label.nii.gz").exists()


def test_cli_require_labels(case_files, tmp_path):
    code = main([str(case_files), str(tmp_path / "out"), "--image-pattern", "*.img.nii.gz", "--require-labels"])
    assert code == 1


@pytest.mark.parametrize("duplicate", ["images", "labels"])
def test_cli_rejects_duplicate_case_ids_before_writing(tmp_path, caplog, duplicate):
    images, labels, out = (tmp_path / name for name in ("images", "labels", "out"))
    for folder in (images, labels, out):
        folder.mkdir()
    (images / "1.nii").touch()
    (labels / "1.nii").touch()
    (tmp_path / duplicate / "1.nrrd").touch()
    manifest = out / "manifest.csv"
    manifest.write_text("previous run")

    assert main([str(images), str(out), "--labels", str(labels)]) == 2
    assert "duplicate case ID '1'" in caplog.text
    for name in ("1.nii", "1.nrrd"):
        assert str(tmp_path / duplicate / name) in caplog.text
    assert manifest.read_text() == "previous run"


def test_cli_empty_input(tmp_path):
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty"), str(tmp_path / "out")]) == 2
