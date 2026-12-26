import csv
import json

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from ctprep.qc import main, report, robust_outliers

SPACING = (0.5, 0.5, 0.5)
ORIGIN = (-2.0, 3.0, 5.0)
DIRECTION = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _write_nifti(path, values):
    image = sitk.GetImageFromArray(np.asarray(values))
    image.SetSpacing(SPACING)
    image.SetOrigin(ORIGIN)
    image.SetDirection(DIRECTION)
    sitk.WriteImage(image, str(path))
    return image


def _geometry(image):
    return {
        "size": list(image.GetSize()),
        "spacing_mm": list(image.GetSpacing()),
        "origin_mm": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
    }


def _rewrite_nifti(path, values):
    old = sitk.ReadImage(str(path))
    image = sitk.GetImageFromArray(np.asarray(values))
    image.CopyInformation(old)
    sitk.WriteImage(image, str(path))


def _rewrite_nifti_preserving_nonfinite(path, values):
    old = nib.load(path)
    nib.save(nib.Nifti1Image(np.asarray(values), old.affine, old.header), path)


def meta(cid, sz=0.25, hu_max=3000.0, labels=(0, 1), normalize=True):
    image = sitk.GetImageFromArray(np.zeros((4, 4, 4), np.float32))
    image.SetSpacing(SPACING)
    image.SetOrigin(ORIGIN)
    image.SetDirection(DIRECTION)
    result = {
        "case_id": cid,
        "source_image": f"source/{cid}.img.nii.gz",
        "source_label": f"source/{cid}.label.nii.gz" if labels is not None else None,
        "config": {"spacing": list(SPACING), "hu_window": [-300.0, 1500.0], "normalize": normalize},
        "input": {"spacing_mm": [0.4, 0.4, sz], "size": [512, 512, 250]},
        "output": _geometry(image),
        "hu_min": -1024.0,
        "hu_max": hu_max,
        "clipped_fraction": 0.6,
    }
    if labels is not None:
        result["label_values"] = list(labels)
    return result


def write_out(out, metas, failed=()):
    out.mkdir()
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "status", "error", "output_size"])
        writer.writeheader()
        for item in metas:
            case_id = item["case_id"]
            writer.writerow({"case_id": case_id, "status": "ok", "error": "", "output_size": ""})
            image_values = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(4, 4, 4)
            if not item["config"]["normalize"]:
                image_values = np.linspace(-300.0, 1500.0, 64, dtype=np.float32).reshape(4, 4, 4)
            _write_nifti(out / f"{case_id}_image.nii.gz", image_values)
            label_values = item.get("label_values")
            if label_values is not None:
                label = np.full((4, 4, 4), label_values[0], np.float32)
                for index, value in enumerate(label_values):
                    label.flat[index] = value
                _write_nifti(out / f"{case_id}_label.nii.gz", label)
            (out / f"{case_id}.json").write_text(json.dumps(item))
        for cid, error in failed:
            writer.writerow({"case_id": cid, "status": "failed", "error": error, "output_size": ""})


@pytest.mark.parametrize("content", ["", "case_id,status\n"])
def test_empty_manifest_fails_qc(tmp_path, content, capsys):
    (tmp_path / "manifest.csv").write_text(content)
    assert main([str(tmp_path)]) == 1
    assert "manifest.csv contains no cases" in capsys.readouterr().out


@pytest.mark.parametrize("content", [None, 'case_id,status\n"unfinished,ok'])
def test_unreadable_manifest_fails_qc(tmp_path, content, capsys):
    if content is not None:
        (tmp_path / "manifest.csv").write_text(content)
    assert main([str(tmp_path)]) == 1
    assert "unreadable manifest.csv" in capsys.readouterr().out


def test_robust_outliers():
    values = {str(i): 1.0 + 0.01 * (i % 3) for i in range(20)}
    values["x"] = 5.0
    assert robust_outliers(values) == ["x"]
    assert robust_outliers({"a": 0.5, "b": 0.5, "c": 0.5, "d": 1.0}) == ["d"]


def test_report_flags_outliers_labels_and_failures(tmp_path, capsys):
    metas = [meta(str(i), hu_max=3000 + 10 * i) for i in range(10)]
    metas.append(meta("thick", sz=2.5))
    metas.append(meta("multi", labels=(0, 1, 2)))
    write_out(tmp_path / "out", metas, failed=[("bad", "geometry mismatch")])

    text = report(tmp_path / "out")

    assert "12 ok, 1 failed" in text
    assert "failed bad: geometry mismatch" in text
    assert "thick: spacing_z_mm = 2.5" in text
    assert "multi: label has non-binary values [2]" in text
    assert "spacing_x_mm" in text and "clipped_fraction" in text
    assert main([str(tmp_path / "out")]) == 1
    assert "output integrity" in capsys.readouterr().out


def test_report_reopens_and_validates_output_niftis(tmp_path):
    case_ids = [
        "missing-image",
        "corrupt-image",
        "bad-geometry",
        "nonfinite",
        "out-of-range",
        "empty-label",
        "nonbinary-label",
        "missing-label",
        "bad-meta-geometry",
    ]
    out = tmp_path / "out"
    write_out(out, [meta(case_id) for case_id in case_ids])

    (out / "missing-image_image.nii.gz").unlink()
    (out / "corrupt-image_image.nii.gz").write_bytes(b"not a nifti")

    label = sitk.ReadImage(str(out / "bad-geometry_label.nii.gz"))
    label.SetOrigin((99.0, 3.0, 5.0))
    sitk.WriteImage(label, str(out / "bad-geometry_label.nii.gz"))

    values = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "nonfinite_image.nii.gz")))
    values.flat[0] = np.nan
    _rewrite_nifti_preserving_nonfinite(out / "nonfinite_image.nii.gz", values)

    values = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "out-of-range_image.nii.gz")))
    values.flat[0] = 2.0
    _rewrite_nifti(out / "out-of-range_image.nii.gz", values)

    _rewrite_nifti(out / "empty-label_label.nii.gz", np.zeros((4, 4, 4), np.uint8))
    values = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "nonbinary-label_label.nii.gz")))
    values.flat[2] = 2
    _rewrite_nifti(out / "nonbinary-label_label.nii.gz", values)
    (out / "missing-label_label.nii.gz").unlink()

    metadata_path = out / "bad-meta-geometry.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["output"]["spacing_mm"][0] = 9.0
    metadata_path.write_text(json.dumps(metadata))

    text = report(out)

    assert "missing-image: missing image" in text
    assert "corrupt-image: unreadable image" in text
    assert "bad-geometry: image/label geometry mismatch" in text
    assert "nonfinite: image contains 1 non-finite voxels" in text
    assert "out-of-range: image range" in text and "outside [0, 1]" in text
    assert "empty-label: label has no foreground voxels" in text
    assert "nonbinary-label: label has non-binary values [2]" in text
    assert "missing-label: missing label" in text
    assert "bad-meta-geometry: image spacing_mm" in text
    assert main([str(out)]) == 1


def test_report_flags_stale_case_and_staging_files(tmp_path):
    out = tmp_path / "out"
    write_out(out, [meta("valid"), meta("image-only", labels=None)], failed=[("failed", "bad input")])
    _write_nifti(out / "orphan_image.nii.gz", np.zeros((2, 2, 2), np.float32))
    _write_nifti(out / "image-only_label.nii.gz", np.zeros((2, 2, 2), np.uint8))
    _write_nifti(out / "failed_image.nii.gz", np.zeros((2, 2, 2), np.float32))
    (out / "orphan.json").write_text("{}")
    (out / ".ctprep-abandoned").mkdir()

    text = report(out)

    assert "stale file orphan_image.nii.gz" in text
    assert "stale file orphan.json" in text
    assert "stale file image-only_label.nii.gz" in text
    assert "stale file failed_image.nii.gz" in text
    assert "stale staging path .ctprep-abandoned" in text
    assert main([str(out)]) == 1


def test_report_accepts_valid_normalized_and_hu_outputs(tmp_path):
    out = tmp_path / "out"
    write_out(out, [meta("normalized"), meta("hu", normalize=False), meta("image-only", labels=None)])

    text = report(out)

    assert "3 ok, 0 failed" in text
    assert "output integrity:\n  all ok" in text
    assert main([str(out)]) == 0


def test_report_on_pipeline_output(case_files, tmp_path):
    from ctprep.cli import main as ctprep

    out = tmp_path / "out"
    ctprep([str(case_files), str(out), "--image-pattern", "*.img.nii.gz", "--labels", str(case_files), "--label-pattern", "*.label.nii.gz"])

    text = report(out)

    assert "1 ok, 0 failed" in text
    assert "output integrity:\n  all ok" in text
    assert main([str(out)]) == 0
