"""Train the ejection fraction model.

    python -m echo_ef.train --data path/to/EchoNet-Dynamic --out runs/ef
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from echo_ef.data import RandomClips, SpreadClips, channel_stats, load_file_list
from echo_ef.engine import mae, pick_device, predict, train_epoch
from echo_ef.model import EFModel

# These may differ between the first run and --resume. Everything else must match.
RESUME_MAY_CHANGE = {"data", "out", "resume", "epochs", "workers", "device", "micro_batch", "grad_checkpoint"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with FileList.csv and Videos/")
    p.add_argument("--out", default="runs/ef", help="folder for checkpoints and the log")
    p.add_argument("--resume", action="store_true", help="continue the run in --out")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--clip-norm", type=float, default=1.0, help="largest allowed gradient norm")
    p.add_argument("--lr-step", type=int, default=15, help="divide the learning rate by 10 every N epochs")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=20, help="clips per optimizer step")
    p.add_argument("--micro-batch", type=int, default=2, help="clips on the GPU at once")
    p.add_argument("--grad-checkpoint", action="store_true", help="less GPU memory, slower steps")
    p.add_argument("--amp", action="store_true", help="fp16. Not for GTX 16-series cards, which can give NaN")
    p.add_argument("--length", type=int, default=32, help="frames per clip")
    p.add_argument("--period", type=int, default=2, help="take every N-th frame")
    p.add_argument("--shift", type=int, default=12, help="random shift augmentation in pixels")
    p.add_argument("--val-clips", type=int, default=3, help="clips averaged per validation video")
    p.add_argument("--limit", type=int, help="use only N videos per split, for a quick trial")
    p.add_argument("--no-pretrained", action="store_true", help="skip the Kinetics-400 weights")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device")
    args = p.parse_args(argv)
    if args.batch_size % args.micro_batch:
        p.error("--batch-size must be a multiple of --micro-batch")
    return args


def save_checkpoint(state, path):
    """Write to a temporary file first, so a crash cannot destroy the previous checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main(argv=None):
    args = parse_args(argv)
    out, device = Path(args.out), pick_device(args.device)
    last_path, best_path, log_path = out / "last.pt", out / "best.pt", out / "log.csv"
    if last_path.exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run. Add --resume to continue it, or pick another --out.")
    if args.resume and not last_path.exists():
        raise SystemExit(f"Nothing to resume: {last_path} does not exist.")
    if device.type == "cpu":
        print("Warning: no GPU in use. Training on the full dataset will take far too long.")
    torch.backends.cudnn.benchmark = True

    files = load_file_list(args.data)
    train_files, val_files = files[files.Split == "TRAIN"], files[files.Split == "VAL"]
    if args.limit:
        train_files = train_files.sample(min(args.limit, len(train_files)), random_state=args.seed)
        val_files = val_files.sample(min(args.limit, len(val_files)), random_state=args.seed)
    if len(train_files) < args.batch_size or val_files.empty:
        raise SystemExit("Need at least --batch-size TRAIN videos and one VAL video.")

    config = vars(args)
    state = None
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        changed = [k for k in config if k not in RESUME_MAY_CHANGE and config[k] != state["config"].get(k)]
        if changed:
            raise SystemExit(f"These options differ from the run being resumed: {', '.join(changed)}")
        mean, std = state["mean"], state["std"]
    else:
        print("Measuring the brightness of a sample of training videos...")
        mean, std = channel_stats(train_files["path"], seed=args.seed)
    train_mean_ef, train_std_ef = float(train_files["EF"].mean()), float(train_files["EF"].std())

    torch.manual_seed(args.seed)
    pretrained = not args.no_pretrained and state is None
    model = EFModel(pretrained, train_mean_ef, train_std_ef, args.grad_checkpoint).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)
    first_epoch, best_mae = 1, float("inf")
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, best_mae = state["epoch"] + 1, state["best_mae"]

    loader_options = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_data = RandomClips(train_files, mean, std, args.length, args.period, args.shift)
    val_data = SpreadClips(val_files, mean, std, args.val_clips, args.length, args.period)
    val_loader = DataLoader(val_data, batch_size=1, **loader_options)

    baseline = mae(val_files["EF"], train_mean_ef)
    print(f"{len(train_files)} training and {len(val_files)} validation videos on {device}")
    print(f"Baseline: always predicting the training average ({train_mean_ef:.1f}%) has val MAE {baseline:.2f}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**config, "mean": mean, "std": std}, indent=2))
    if state is None:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_rmse", "val_mae", "baseline_mae", "lr", "minutes"])

    for epoch in range(first_epoch, args.epochs + 1):
        started = time.time()
        # Seeding by epoch makes a resumed run see the same clips as an uninterrupted one.
        torch.manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_data, args.micro_batch, shuffle=True, drop_last=True, **loader_options)
        lr = scheduler.get_last_lr()[0]
        train_mse = train_epoch(
            model, train_loader, optimizer, scaler, device, args.batch_size // args.micro_batch, args.clip_norm, args.amp
        )
        scheduler.step()
        clip_predictions, truth = predict(model, val_loader, device, args.micro_batch, args.amp)
        val_mae = mae(truth, clip_predictions.mean(1))
        is_best = val_mae < best_mae
        best_mae = min(best_mae, val_mae)

        minutes = (time.time() - started) / 60
        print(
            f"epoch {epoch}/{args.epochs}  train RMSE {train_mse**0.5:.2f}  val MAE {val_mae:.2f}"
            f"{' (best)' if is_best else ''}  {minutes:.1f} min", flush=True
        )
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, f"{train_mse**0.5:.4f}", f"{val_mae:.4f}", f"{baseline:.4f}", lr, f"{minutes:.2f}"]
            )
        shared = {
            "epoch": epoch, "model": model.state_dict(), "config": config, "mean": mean, "std": std,
            "train_mean_ef": train_mean_ef, "val_mae": val_mae,
        }
        # best.pt first: if the power goes between the two, resuming repeats this epoch.
        if is_best:
            save_checkpoint(shared, best_path)
        save_checkpoint(
            {
                **shared, "best_mae": best_mae, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            },
            last_path,
        )
    print(f"Done. Best val MAE {best_mae:.2f}, saved in {best_path}")


if __name__ == "__main__":
    main()
