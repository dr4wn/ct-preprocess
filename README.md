# ctprep

![ci](https://github.com/dr4wn/ct-preprocess/actions/workflows/ci.yml/badge.svg)

Preprocessing pipeline for coronary CT angiography (CTA) volumes, built to hand clean, consistent data to ML training jobs. It reads DICOM series or NIfTI/NRRD files, resamples to a fixed voxel spacing, clips and normalizes Hounsfield units, checks that each label mask sits on the same voxel grid as its scan, and writes a metadata file per case plus a batch manifest.

## Pipeline

1. **Read** a DICOM series directory or a volume file. DICOM rescale slope and intercept are applied on read, so voxels are in HU.
2. **Check geometry** when a label is given. Size, spacing, origin and direction must match within 0.001, or the case fails before anything is written.
3. **Resample** to target spacing (default 0.5 mm isotropic). Scans use linear interpolation in float32 and labels use nearest neighbor, so masks never gain new values. Origin and direction are kept.
4. **Clip HU** to a window (default -300 to 1500). The upper bound sits above 1000 HU so dense calcified plaque is kept.
5. **Normalize** the window to [0, 1]. Skip with `--no-normalize`.
6. **Write** `<case>_image.nii.gz`, `<case>_label.nii.gz` and `<case>.json` (input and output geometry, HU range, fraction of voxels clipped, label values).

## Install

```bash
git clone https://github.com/dr4wn/ct-preprocess.git
cd ct-preprocess
pip install -e ".[dev]"
```

## Usage

A folder of DICOM series, one series per subfolder:

```bash
ctprep scans/ out/
```

Images and labels in one folder, named like `1.img.nii.gz` and `1.label.nii.gz`:

```bash
ctprep data/ out/ \
  --image-pattern "*.img.nii.gz" \
  --labels data/ --label-pattern "*.label.nii.gz" \
  --require-labels
```

Images and labels in separate folders with matching file names, plus custom spacing and HU window:

```bash
ctprep scans/ out/ --labels labels/ --spacing 0.4 0.4 0.4 --hu -200 1200
```

Every run writes `out/manifest.csv`. A case that fails is logged there with its error and the batch keeps going. The exit code is 0 when all cases pass, 1 when any fail and 2 when no inputs are found.

From Python:

```python
from ctprep import Config, process_case

meta = process_case("case01", "scans/case01", "out/", Config(spacing=(0.5, 0.5, 0.5)), label_path="labels/case01.nii.gz")
```

## Preview

`ctprep-preview` draws the original and processed volumes side by side at the same physical location, choosing the axial slice with the most label voxels and outlining the label in both panels. It needs matplotlib (`pip install -e ".[viz]"`).

```bash
ctprep data/ out/ --image-pattern "*.img.nii.gz" --labels data/ --label-pattern "*.label.nii.gz"
ctprep-preview data/1.img.nii.gz out/ 1 --label data/1.label.nii.gz
```

This writes `docs/1_preview.png`. Embed it here with `![before and after](docs/1_preview.png)`.

## Data

Public coronary CTA datasets with artery labels include [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) and ASOCA (Automated Segmentation of Coronary Arteries challenge). Read each dataset's license and access terms before use, and adjust `--image-pattern` / `--label-pattern` to its file names. No imaging data is stored in this repo.

## Requirements and tests

Each requirement maps to the tests that check it, the way a regulated (SaMD) project traces requirements to verification.

| ID | Requirement | Tests |
| --- | --- | --- |
| R1 | Read DICOM series (in HU) and volume files | `test_reads_dicom_series_in_hu`, `test_reads_volume_file` |
| R2 | Reject missing files, empty folders and empty batches | `test_missing_file_raises`, `test_empty_dir_raises`, `test_cli_empty_input` |
| R3 | Resample to target spacing, keeping origin, direction and physical extent | `test_resample_sets_spacing_and_size`, `test_resample_keeps_origin_and_direction`, `test_resample_preserves_physical_extent`, `test_image_resample_is_float32` |
| R4 | Resample labels without creating new label values | `test_label_resample_adds_no_new_values` |
| R5 | Reject invalid spacing | `test_resample_rejects_bad_spacing` |
| R6 | Clip HU to the window; reject an inverted window | `test_clip_hu_bounds`, `test_clip_hu_rejects_inverted_window` |
| R7 | Normalize the window to [0, 1], or keep HU when disabled | `test_normalize_maps_window_to_unit_range`, `test_no_normalize_keeps_hu` |
| R8 | Stop a case before writing output if image and label grids differ | `test_check_geometry_passes_on_match`, `test_check_geometry_reports_mismatch`, `test_process_case_rejects_misaligned_label` |
| R9 | Write per-case outputs and metadata | `test_process_case_writes_outputs` |
| R10 | Keep a batch running after a bad case and record it in the manifest | `test_cli_batch_continues_after_bad_case`, `test_cli_require_labels` |
| R11 | Derive case IDs from file names and patterns | `test_case_id` |

Tests build synthetic CT volumes (air background, 400 HU contrast-filled sphere, 1200 HU calcium core), so CI needs no patient data. Run them with `pytest`.

## License

MIT
