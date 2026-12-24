import json

import numpy as np
import pytest

from ctprep.baseline import dice, labeled_cases, load_or_make_split, validate_split
from ctprep.cli import main
from phantom import phantom, write_case


def test_dice_known_values():
    a = np.zeros((4, 4, 4), np.uint8)
    b = a.copy()
    a[:2] = 1
    b[1:3] = 1
    assert dice(a, b) == pytest.approx(0.5)
    assert dice(a, a) == 1.0
    assert dice(a, np.zeros_like(a)) == 0.0
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_split_is_case_level_and_reproducible(tmp_path):
    cases = [str(i) for i in range(1, 11)]
    s1 = load_or_make_split(tmp_path / "a.json", cases, 0.2, seed=3)
    s2 = load_or_make_split(tmp_path / "b.json", list(reversed(cases)), 0.2, seed=3)
    assert s1 == s2
    assert len(s1["val"]) == 2 and not set(s1["train"]) & set(s1["val"])
    assert sorted(s1["train"] + s1["val"], key=int) == cases
    # an existing file wins over new arguments
    assert load_or_make_split(tmp_path / "a.json", cases, 0.5, seed=9) == s1
    assert json.loads((tmp_path / "a.json").read_text()) == s1


def test_split_rejects_unknown_cases(tmp_path):
    load_or_make_split(tmp_path / "s.json", ["1", "2", "3"])
    with pytest.raises(ValueError, match="missing"):
        load_or_make_split(tmp_path / "s.json", ["1", "2"])


def test_split_rejects_unassigned_new_cases(tmp_path):
    load_or_make_split(tmp_path / "s.json", ["1", "2", "3"])
    with pytest.raises(ValueError, match="not assigned"):
        load_or_make_split(tmp_path / "s.json", ["1", "2", "3", "4"])


@pytest.mark.parametrize(
    "split, message",
    [
        ({"train": [], "val": ["1"]}, "non-empty"),
        ({"train": ["1"], "val": []}, "non-empty"),
        ({"train": ["1", "1"], "val": ["2"]}, "duplicate"),
        ({"train": ["1", "2"], "val": ["2"]}, "overlap"),
        ({"train": [1], "val": ["2"]}, "strings"),
    ],
)
def test_validate_split_rejects_invalid_partitions(split, message):
    with pytest.raises(ValueError, match=message):
        validate_split(split)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1, float("nan")])
def test_split_rejects_invalid_val_fraction(tmp_path, fraction):
    with pytest.raises(ValueError, match="val_fraction"):
        load_or_make_split(tmp_path / "s.json", ["1", "2"], fraction)


def test_split_rejects_duplicate_available_cases(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_or_make_split(tmp_path / "s.json", ["1", "1", "2"])


def test_split_needs_two_cases(tmp_path):
    with pytest.raises(ValueError, match="at least 2"):
        load_or_make_split(tmp_path / "s.json", ["1"])


def test_labeled_cases_reads_manifest(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    for i in (1, 2):
        write_case(data, str(i), *phantom(i, n=24))
    (data / "3.img.nii.gz").write_bytes(b"broken")
    main([str(data), str(out), "--image-pattern", "*.img.nii.gz", "--labels", str(data), "--label-pattern", "*.label.nii.gz", "--spacing", "1", "1", "1"])
    assert labeled_cases(out) == ["1", "2"]


def test_phantom_has_vessels_and_unlabeled_contrast():
    arr, lab = phantom(0, n=48)
    assert lab.any() and lab.mean() < 0.1
    # contrast-filled voxels outside the label are the chamber
    assert ((arr > 250) & (lab == 0)).sum() > 100
