"""Score a trained model, averaging several clips per video.

    python -m echo_ef.evaluate --data path/to/EchoNet-Dynamic --checkpoint runs/ef/best.pt

Uses the VAL split unless told otherwise. Run `--split test` once, at the very end.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from echo_ef.data import SpreadClips, load_file_list
from echo_ef.engine import pick_device, predict, regression_metrics
from echo_ef.model import EFModel


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with FileList.csv and Videos/")
    p.add_argument("--checkpoint", default="runs/ef/best.pt")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--clips", type=int, default=5, help="clips averaged per video")
    p.add_argument("--clip-batch", type=int, default=2, help="clips on the GPU at once")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = pick_device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = EFModel(pretrained=False).to(device)
    model.load_state_dict(state["model"])

    files = load_file_list(args.data)
    files = files[files.Split == args.split.upper()]
    if files.empty:
        raise SystemExit(f"FileList.csv has no {args.split.upper()} videos.")
    config = state["config"]
    data = SpreadClips(files, state["mean"], state["std"], args.clips, config["length"], config["period"])
    loader = DataLoader(data, batch_size=1, num_workers=args.workers, pin_memory=device.type == "cuda")
    per_clip, truth = predict(model, loader, device, args.clip_batch)
    averaged = per_clip.mean(1)

    results = {
        "split": args.split,
        "videos": len(files),
        "epoch": state["epoch"],
        f"average_of_{args.clips}_clips": regression_metrics(truth, averaged),
        "one_middle_clip": regression_metrics(truth, per_clip[:, args.clips // 2]),
        "baseline_training_average": regression_metrics(truth, np.full(len(truth), state["train_mean_ef"])),
    }
    out = Path(args.checkpoint).parent
    (out / f"{args.split}_metrics.json").write_text(json.dumps(results, indent=2))
    table = pd.DataFrame({"FileName": files["FileName"].tolist(), "EF": truth, "predicted": averaged})
    table.to_csv(out / f"{args.split}_predictions.csv", index=False)

    print(f"{args.split.upper()}: {len(files)} videos, checkpoint from epoch {state['epoch']}")
    for name, m in results.items():
        if isinstance(m, dict):
            low, high = m["mae_95ci"]
            r2 = "n/a" if m["r2"] is None else f"{m['r2']:.3f}"
            print(f"  {name:28} MAE {m['mae']:5.2f} (95% CI {low:.2f} to {high:.2f})  RMSE {m['rmse']:5.2f}  R2 {r2}")
    return results


if __name__ == "__main__":
    main()
