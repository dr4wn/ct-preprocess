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

Case IDs must be unique within the images and within the labels. If two images or two labels share an ID (for example, `1.nii` and `1.nrrd`), ctprep reports both paths and exits with code 2 before writing any files. No images found also returns 2.

Once processing starts, ctprep writes `out/manifest.csv`. A case that fails is logged there with its error and the batch keeps going. Case files are staged before replacing an earlier result. A failed write restores the earlier set, and a successful image-only rerun removes an obsolete label. The exit code is 0 when all cases pass and 1 when any fail.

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

Public coronary CTA datasets with artery labels include ImageCAS and ASOCA (Automated Segmentation of Coronary Arteries challenge). Read each dataset's license and access terms before use, and adjust `--image-pattern` / `--label-pattern` to its file names. No imaging data is stored in this repo.

### ImageCAS

- Hosted on Kaggle: <https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas> (version 3, updated 2023-11-30). The project page is <https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT>, and the paper is Zeng et al., Comput Med Imaging Graph 2023, doi:10.1016/j.compmedimag.2023.102287 (<https://www.sciencedirect.com/science/article/abs/pii/S0895611123001052>, PubMed 37634975).
- License: CC BY-NC 4.0 (<https://creativecommons.org/licenses/by-nc/4.0/>), as listed on the Kaggle page. Non-commercial use only, with attribution.
- Access: downloading needs a Kaggle account and an API token (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`). The GitHub page also offers a link and password by email from the author.
- Size: about 89 GB, packed as 5 split zips of 200 cases each (`1-200`, ..., `801-1000`). Each split zip is four 4.29 GB parts (`.z01`-`.z04`) plus a final part named `.change2zip`. Rename that part to `.zip`, then extract with a tool that reads split archives (`7z x 1-200.zip`). You need about 18 GB free for one block before extraction, so one block cannot be fetched on a small laptop.
- Files are named `<n>.img.nii.gz` / `<n>.label.nii.gz` and match the command under Usage.

## Segmentation baseline

A patch-based 3D U-Net (MONAI) trained on a ctprep output dir, to show that the pipeline output trains a model. The training code is in an optional extra, so the core install stays limited to SimpleITK, numpy and nibabel:

```bash
pip install -e ".[train]"   # torch==2.14.1, monai==1.6.2
```

It runs on CUDA if available, then Apple MPS, then CPU. On Apple Silicon, use an arm64 Python (`python -c "import platform; print(platform.machine())"` should print `arm64`); x86_64 Python under Rosetta has no MPS.

1. **QC** the preprocessed set: `ctprep-qc out/` prints spacing, slice count, HU min/max and clipped fraction (min, p5, median, p95, max), then reopens every successful image and expected label. It checks readable 3D NIfTIs, recorded and image/label geometry, finite values, the configured normalized or HU range, binary nonempty labels, and stale case or staging files. Outliers remain informational; failed cases or integrity errors make the command exit 1.
2. **Train**: `ctprep-train out/ runs/name` reads `manifest.csv`, keeps the `ok` cases that have a label, and makes a case-level train/val split (`--val-fraction`, `--seed`). It writes the split to `runs/name/split.json`, and later runs reuse that file (or one passed with `--split`). Each step samples `--samples` patches per volume, half of them centred on artery voxels, and trains with Dice + cross-entropy loss. Every `--val-every` epochs it runs sliding-window inference on the validation cases and saves the best checkpoint to `best.pt`. At the end it writes per-case Dice to `val_dice.csv`, and the mean Dice, train time and loss history to `val_metrics.json`.
3. **Evaluate** a saved run again: `ctprep-eval out/ runs/name` writes `eval_dice.csv` and `eval_metrics.json`.

Full-scale training on a GPU machine (about 100 GB of disk for the zips, extracted data and outputs):

```bash
ctprep imagecas/ out/ --image-pattern "*.img.nii.gz" \
  --labels imagecas/ --label-pattern "*.label.nii.gz" --require-labels --spacing 0.5 0.5 0.5
ctprep-qc out/ > out/qc.txt
ctprep-train out/ runs/imagecas --patch 96 96 96 --epochs 300 --batch-cases 2 --samples 4 --val-every 10 --workers 8
```

### Smoke-scale result (synthetic, not a benchmark)

Without a Kaggle token, and with a 3 GB data cap that is smaller than one 4.29 GB archive part, no ImageCAS data was downloaded. The smoke run instead uses 12 synthetic phantoms from `tests/phantom.py`. Each phantom is 72³ voxels at 0.7 mm with noisy soft tissue, an unlabeled contrast-filled chamber and 2-3 labeled curved vessels at a similar HU. The run goes through the same ctprep → QC → train → evaluate path. These numbers show that the code runs end to end and that the model learns. They say nothing about coronary segmentation quality on real CTA.

```bash
python tests/phantom.py data/phantoms 12
ctprep data/phantoms out/phantoms --image-pattern "*.img.nii.gz" \
  --labels data/phantoms --label-pattern "*.label.nii.gz" --require-labels --spacing 1 1 1
ctprep-qc out/phantoms
ctprep-train out/phantoms runs/smoke --patch 48 48 48 --epochs 60 --val-every 10 --val-fraction 0.25
```

Result on an Apple M1 (8 GB, MPS). The run stopped at epoch 20 of 60 when its shell session ended. These are `ctprep-eval` scores for the epoch-20 checkpoint (split seed 0, 9 train / 3 val phantoms, about 129 s of training from `split.json` to the last checkpoint write):

| val case | Dice |
| --- | --- |
| 6 | 0.6077 |
| 7 | 0.7286 |
| 10 | 0.7009 |
| mean (3 cases) | 0.6790 |

The loss fell from 1.61 (epoch 1) to 0.47 (epoch 20), and validation Dice rose from 0.53 at epoch 10 to 0.68 at epoch 20.

With smaller patches and a narrower U-Net, the CPU smoke run completed all 60 epochs on the same
split. The best checkpoint was at epoch 60, with mean Dice of 0.7313 over the three synthetic
validation cases.

```bash
OMP_NUM_THREADS=2 ctprep-train out/phantoms runs/compact-smoke --patch 24 24 24 \
  --channels 4 8 16 --batch-cases 1 --samples 2 --epochs 60 --val-every 10 --val-fraction 0.25
```

## Requirements and tests

Each requirement maps to the tests that check it, the way a regulated (SaMD) project traces requirements to verification.

| ID | Requirement | Tests |
| --- | --- | --- |
| R1 | Read DICOM series in HU with their patient orientation, and read volume files | `test_reads_dicom_series_in_hu_and_preserves_orientation`, `test_reads_volume_file` |
| R2 | Reject missing files, empty folders and empty batches | `test_missing_file_raises`, `test_empty_dir_raises`, `test_cli_empty_input` |
| R3 | Resample to target spacing, keeping origin, direction and physical extent | `test_resample_sets_spacing_and_size`, `test_resample_keeps_origin_and_direction`, `test_resample_preserves_physical_extent`, `test_image_resample_is_float32` |
| R4 | Resample labels without creating new label values | `test_label_resample_adds_no_new_values` |
| R5 | Reject invalid spacing | `test_resample_rejects_bad_spacing` |
| R6 | Clip HU to the window; reject an inverted window | `test_clip_hu_bounds`, `test_clip_hu_rejects_inverted_window` |
| R7 | Normalize the window to [0, 1], or keep HU when disabled | `test_normalize_maps_window_to_unit_range`, `test_no_normalize_keeps_hu` |
| R8 | Stop a case before writing output if image and label grids differ | `test_check_geometry_passes_on_match`, `test_check_geometry_reports_mismatch`, `test_process_case_rejects_misaligned_label` |
| R9 | Replace per-case outputs and metadata as a set, without partial or stale files | `test_process_case_writes_outputs`, `test_process_case_removes_stale_label`, `test_process_case_leaves_no_partial_outputs_when_staging_fails`, `test_process_case_restores_previous_outputs_when_commit_fails` |
| R10 | Keep a batch running after a bad case and record it in the manifest | `test_cli_batch_continues_after_bad_case`, `test_cli_require_labels` |
| R11 | Derive case IDs from file names and patterns | `test_case_id` |
| R12 | QC report and gate: distributions and outliers, readable output NIfTIs, geometry, finite configured ranges, binary nonempty labels, failed cases and stale files | `test_robust_outliers`, `test_report_flags_outliers_labels_and_failures`, `test_report_reopens_and_validates_output_niftis`, `test_report_flags_stale_case_and_staging_files`, `test_report_accepts_valid_normalized_and_hu_outputs`, `test_report_on_pipeline_output` |
| R13 | Case-level train/val split, written and reused only when it is complete, unique and disjoint | `test_split_is_case_level_and_reproducible`, `test_split_rejects_unknown_cases`, `test_split_rejects_unassigned_new_cases`, `test_validate_split_rejects_invalid_partitions`, `test_split_needs_two_cases`, `test_labeled_cases_reads_manifest` |
| R14 | Per-case Dice | `test_dice_known_values` |
| R15 | Train, checkpoint and evaluate on ctprep output (skipped without the train extra) | `test_train_and_eval_tiny_run` |

Tests build synthetic CT volumes (air background, 400 HU contrast-filled sphere, 1200 HU calcium core, plus the vessel phantoms in `tests/phantom.py`), so CI needs no patient data. Run them with `pytest`. The core CI matrix installs `.[dev]`; a separate Python 3.11 CPU job installs `.[dev,train]` and runs the train/evaluate smoke test.

## License

MIT
