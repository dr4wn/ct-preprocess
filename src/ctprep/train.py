"""Patch-based 3D U-Net baseline trained on a ctprep output dir. Needs the train extra."""
import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from monai.transforms import Compose, RandCropByPosNegLabeld, SpatialPadd
from monai.utils import set_determinism

from .baseline import dice, labeled_cases, load_or_make_split, validate_split

log = logging.getLogger("ctprep.train")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(channels) -> UNet:
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=tuple(channels),
        strides=(2,) * (len(channels) - 1),
        num_res_units=2,
        norm="instance",
    )


def load_case(item: dict) -> dict:
    """Read ctprep outputs as channel-first float arrays (z, y, x); label binarized to arteries vs background."""
    img = sitk.GetArrayFromImage(sitk.ReadImage(item["image"]))
    lab = sitk.GetArrayFromImage(sitk.ReadImage(item["label"]))
    return {**item, "image": img[None].astype(np.float32), "label": (lab[None] > 0).astype(np.float32)}


def items(out_dir: Path, cases) -> list[dict]:
    return [{"case_id": c, "image": str(out_dir / f"{c}_image.nii.gz"), "label": str(out_dir / f"{c}_label.nii.gz")} for c in cases]


@torch.no_grad()
def evaluate(model, out_dir: Path, cases, patch, device) -> dict[str, float]:
    model.eval()
    scores = {}
    for item in items(out_dir, cases):
        case = load_case(item)
        # Keep the input and stitched output on CPU. MONAI moves only each window batch to the model device.
        x = torch.from_numpy(case["image"])[None]
        logits = sliding_window_inference(x, patch, 4, model, overlap=0.25, sw_device=device, device="cpu")
        scores[item["case_id"]] = dice(logits.argmax(1)[0].numpy(), case["label"][0])
    return scores


def write_scores(run_dir: Path, scores: dict[str, float], info: dict, name: str = "val") -> float:
    """Write <name>_dice.csv (per case) and <name>_metrics.json (mean plus run info)."""
    mean = float(np.mean(list(scores.values())))
    with open(run_dir / f"{name}_dice.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "dice"])
        w.writerows((c, f"{d:.4f}") for c, d in scores.items())
    (run_dir / f"{name}_metrics.json").write_text(json.dumps({**info, "val_cases": len(scores), "mean_dice": mean, "per_case_dice": scores}, indent=2))
    for c, d in scores.items():
        log.info("val %s dice %.4f", c, d)
    log.info("mean val dice %.4f over %d cases", mean, len(scores))
    return mean


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="ctprep-train", description="Train a patch-based 3D U-Net on ctprep output")
    ap.add_argument("data", type=Path, help="ctprep output dir holding manifest.csv")
    ap.add_argument("run", type=Path, help="dir for split, checkpoint and scores")
    ap.add_argument("--split", type=Path, help="split file; reused if present, default <run>/split.json")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch", type=int, nargs=3, default=(96, 96, 96), metavar=("Z", "Y", "X"))
    ap.add_argument("--channels", type=int, nargs="+", default=(16, 32, 64, 128, 256))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-cases", type=int, default=2, help="volumes per batch")
    ap.add_argument("--samples", type=int, default=4, help="patches per volume, half centred on artery")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=10, help="epochs between validation runs")
    ap.add_argument("--workers", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    args.run.mkdir(parents=True, exist_ok=True)
    set_determinism(args.seed)
    split = load_or_make_split(args.split or args.run / "split.json", labeled_cases(args.data), args.val_fraction, args.seed)
    device, patch = pick_device(), tuple(args.patch)
    log.info("device %s, %d train / %d val cases", device, len(split["train"]), len(split["val"]))

    keys = ["image", "label"]
    # shortcut: reloads each gz volume every epoch and no augmentation; full ImageCAS wants PersistentDataset and flips/intensity jitter
    train_ds = Dataset(
        items(args.data, split["train"]),
        Compose([
            load_case,
            SpatialPadd(keys, patch),
            RandCropByPosNegLabeld(keys, "label", patch, pos=1, neg=1, num_samples=args.samples),
        ]),
    )
    loader = DataLoader(train_ds, batch_size=args.batch_cases, shuffle=True, num_workers=args.workers)
    model = build_model(args.channels).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt = args.run / "best.pt"

    best, history, t0 = -1.0, [], time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            opt.zero_grad()
            loss = loss_fn(model(batch["image"].to(device)), batch["label"].to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "loss": float(np.mean(losses))}
        if epoch % args.val_every == 0 or epoch == args.epochs:
            scores = evaluate(model, args.data, split["val"], patch, device)
            row["val_dice"] = float(np.mean(list(scores.values())))
            if row["val_dice"] > best:
                best = row["val_dice"]
                torch.save({"model": model.state_dict(), "channels": list(args.channels), "patch": list(patch), "epoch": epoch}, ckpt)
        history.append(row)
        log.info("epoch %d %s", epoch, " ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "epoch"))
    train_seconds = time.perf_counter() - t0

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    scores = evaluate(model, args.data, split["val"], patch, device)
    info = {"device": str(device), "train_cases": len(split["train"]), "train_seconds": round(train_seconds, 3),
            "best_epoch": state["epoch"], "args": {k: str(v) for k, v in vars(args).items()}, "history": history}
    write_scores(args.run, scores, info)
    return 0


def eval_main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="ctprep-eval", description="Per-case validation Dice for a trained run")
    ap.add_argument("data", type=Path, help="ctprep output dir")
    ap.add_argument("run", type=Path, help="run dir holding best.pt and split.json")
    ap.add_argument("--split", type=Path, help="default <run>/split.json")
    args = ap.parse_args(argv)
    split = validate_split(
        json.loads((args.split or args.run / "split.json").read_text()),
        labeled_cases(args.data),
    )
    device = pick_device()
    state = torch.load(args.run / "best.pt", map_location=device)
    model = build_model(state["channels"]).to(device)
    model.load_state_dict(state["model"])
    scores = evaluate(model, args.data, split["val"], tuple(state["patch"]), device)
    write_scores(args.run, scores, {"device": str(device), "checkpoint_epoch": state["epoch"]}, name="eval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
