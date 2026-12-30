import argparse
import csv
import logging
import sys
from pathlib import Path

from .io import VOLUME_SUFFIXES, is_volume_file
from .pipeline import Config, process_case

log = logging.getLogger("ctprep")


def case_id(path: Path, pattern: str | None) -> str:
    name = path.name
    if pattern and pattern.startswith("*") and name.endswith(pattern[1:]):
        return name[: -len(pattern) + 1]
    for suffix in VOLUME_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_images(root: Path, pattern: str | None) -> list[Path]:
    if pattern:
        return sorted(root.glob(pattern))
    # subdirs are DICOM series, files are volumes
    return sorted(p for p in root.iterdir() if p.is_dir() or is_volume_file(p))


def index_cases(root: Path | None, pattern: str | None) -> dict[str, Path]:
    if root is None:
        return {}
    cases: dict[str, Path] = {}
    for path in find_images(root, pattern):
        cid = case_id(path, pattern)
        if cid in cases:
            raise ValueError(f"duplicate case ID {cid!r} for {cases[cid]} and {path}")
        cases[cid] = path
    return cases


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="ctprep", description="Preprocess coronary CTA volumes for ML")
    ap.add_argument("input", type=Path, help="dir of volume files or DICOM series subdirs")
    ap.add_argument("output", type=Path)
    ap.add_argument("--image-pattern", help='glob for images, e.g. "*.img.nii.gz"')
    ap.add_argument("--labels", type=Path, help="dir of label volumes (may equal input)")
    ap.add_argument("--label-pattern", help='glob for labels, e.g. "*.label.nii.gz"')
    ap.add_argument("--spacing", type=float, nargs=3, default=Config.spacing, metavar=("X", "Y", "Z"))
    ap.add_argument("--hu", type=float, nargs=2, default=Config.hu_window, metavar=("LOW", "HIGH"))
    ap.add_argument("--no-normalize", action="store_true", help="keep clipped HU, skip [0, 1] scaling")
    ap.add_argument("--require-labels", action="store_true", help="fail cases with no matching label")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(spacing=tuple(args.spacing), hu_window=tuple(args.hu), normalize=not args.no_normalize)
    try:
        images = index_cases(args.input, args.image_pattern)
        if not images:
            raise ValueError(f"no images found in {args.input}")
        labels = index_cases(args.labels, args.label_pattern)
    except ValueError as e:
        log.error("%s", e)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for cid, path in images.items():
        label = labels.get(cid)
        try:
            if args.require_labels and label is None:
                raise ValueError("no matching label")
            meta = process_case(cid, path, args.output, cfg, label)
            rows.append({"case_id": cid, "status": "ok", "error": "", "output_size": meta["output"]["size"]})
            log.info("%s ok", cid)
        except Exception as e:  # one bad case should not stop the batch
            failed += 1
            rows.append({"case_id": cid, "status": "failed", "error": str(e), "output_size": ""})
            log.error("%s failed: %s", cid, e)

    with open(args.output / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "status", "error", "output_size"])
        w.writeheader()
        w.writerows(rows)
    log.info("%d ok, %d failed", len(rows) - failed, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
