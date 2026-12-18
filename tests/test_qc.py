import csv
import json

from ctprep.qc import main, report, robust_outliers


def write_out(out, metas, failed=()):
    out.mkdir()
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "status", "error", "output_size"])
        w.writeheader()
        for m in metas:
            w.writerow({"case_id": m["case_id"], "status": "ok", "error": "", "output_size": ""})
            (out / f"{m['case_id']}.json").write_text(json.dumps(m))
        for cid, err in failed:
            w.writerow({"case_id": cid, "status": "failed", "error": err, "output_size": ""})


def meta(cid, sz=0.25, hu_max=3000.0, labels=(0, 1)):
    return {"case_id": cid, "input": {"spacing_mm": [0.4, 0.4, sz], "size": [512, 512, 250]},
            "hu_min": -1024.0, "hu_max": hu_max, "clipped_fraction": 0.6, "label_values": list(labels)}


def test_robust_outliers():
    vals = {str(i): 1.0 + 0.01 * (i % 3) for i in range(20)}
    vals["x"] = 5.0
    assert robust_outliers(vals) == ["x"]
    # mad of zero: everything off the shared value is flagged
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
    assert "multi: values [0, 1, 2]" in text
    assert "spacing_x_mm" in text and "clipped_fraction" in text
    assert main([str(tmp_path / "out")]) == 0
    assert "outliers" in capsys.readouterr().out


def test_report_on_pipeline_output(case_files, tmp_path):
    from ctprep.cli import main as ctprep

    out = tmp_path / "out"
    ctprep([str(case_files), str(out), "--image-pattern", "*.img.nii.gz", "--labels", str(case_files), "--label-pattern", "*.label.nii.gz"])
    text = report(out)
    assert "1 ok, 0 failed" in text and "all ok" in text
