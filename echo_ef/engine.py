"""Training step, multi-clip prediction and metrics."""

import numpy as np
import torch
from torch.nn.functional import mse_loss
from tqdm import tqdm


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def train_epoch(model, loader, optimizer, scaler, device, accumulate, clip_norm=1.0, amp=False):
    """One pass over the training clips. Returns the mean squared error in EF points.

    Gradients of `accumulate` small batches are averaged before each optimizer step, so the
    step matches one large batch. The gradient is then clipped to `clip_norm`: without that, the
    first steps on this network are large enough to stop it from learning at all. The loader must yield full batches (drop_last=True).
    """
    model.train()
    total, seen = 0.0, 0
    steps = len(loader) // accumulate * accumulate  # leave out a partial last step
    optimizer.zero_grad(set_to_none=True)
    for i, (clips, ef) in enumerate(tqdm(loader, total=steps, desc="train", leave=False)):
        if i == steps:
            break
        clips, ef = clips.to(device, non_blocking=True), ef.to(device, non_blocking=True)
        with torch.autocast(device.type, torch.float16, enabled=amp):
            predicted = model(clips)
        loss = mse_loss(predicted.float(), ef)
        if not torch.isfinite(loss):
            hint = " Run again without --amp." if amp else " Try a lower --lr."
            raise RuntimeError(f"The loss became {loss.item()} at batch {i}.{hint}")
        scaler.scale(loss / model.ef_std**2 / accumulate).backward()
        if (i + 1) % accumulate == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(ef)
        seen += len(ef)
    return total / seen


@torch.inference_mode()
def predict(model, loader, device, clip_batch=4, amp=False):
    """Predict every clip of every video. Returns (videos x clips) predictions and true EFs."""
    model.eval()
    predictions, truth = [], []
    for clips, ef in tqdm(loader, desc="predict", leave=False):
        videos, n_clips = clips.shape[:2]
        with torch.autocast(device.type, torch.float16, enabled=amp):
            out = [model(part.to(device)).float().cpu() for part in clips.flatten(0, 1).split(clip_batch)]
        predictions.append(torch.cat(out).view(videos, n_clips))
        truth.append(ef)
    return torch.cat(predictions).numpy(), torch.cat(truth).numpy()


def mae(truth, predicted):
    return float(np.mean(np.abs(np.asarray(truth) - np.asarray(predicted))))


def regression_metrics(truth, predicted, n_boot=2000, seed=0):
    """MAE with a 95% bootstrap interval over videos, plus RMSE and R2."""
    truth = np.asarray(truth, np.float64)
    error = truth - np.asarray(predicted, np.float64)
    picks = np.random.default_rng(seed).integers(0, len(error), (n_boot, len(error)))
    low, high = np.percentile(np.abs(error)[picks].mean(1), [2.5, 97.5])
    spread = np.sum((truth - truth.mean()) ** 2)
    return {
        "mae": float(np.abs(error).mean()),
        "mae_95ci": [float(low), float(high)],
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / spread) if spread > 0 else None,
    }
