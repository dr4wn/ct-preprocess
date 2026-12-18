import csv
import json

import pytest

pytest.importorskip("monai")

from ctprep.cli import main as ctprep
from ctprep.train import eval_main, main
from phantom import phantom, write_case


def test_train_and_eval_tiny_run(tmp_path):
    data, out, run = tmp_path / "data", tmp_path / "out", tmp_path / "run"
    for i in range(1, 4):
        write_case(data, str(i), *phantom(i, n=24), spacing=1.0)
    ctprep([str(data), str(out), "--image-pattern", "*.img.nii.gz", "--labels", str(data), "--label-pattern", "*.label.nii.gz", "--spacing", "1", "1", "1"])

    args = [str(out), str(run), "--patch", "16", "16", "16", "--channels", "4", "8", "--epochs", "2", "--samples", "2", "--val-fraction", "0.34"]
    assert main(args) == 0
    split = json.loads((run / "split.json").read_text())
    assert len(split["val"]) == 1 and len(split["train"]) == 2
    rows = list(csv.DictReader(open(run / "val_dice.csv")))
    assert [r["case_id"] for r in rows] == split["val"]
    assert all(0.0 <= float(r["dice"]) <= 1.0 for r in rows)
    metrics = json.loads((run / "val_metrics.json").read_text())
    assert len(metrics["history"]) == 2 and metrics["train_seconds"] > 0

    assert eval_main([str(out), str(run)]) == 0
    assert json.loads((run / "eval_metrics.json").read_text())["per_case_dice"] == pytest.approx(metrics["per_case_dice"], abs=1e-6)
