"""Reading EchoNet-Dynamic: file list, videos, clips and normalization."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SPLITS = ("TRAIN", "VAL", "TEST")


def load_file_list(data_dir):
    """Read FileList.csv, add a `path` column and check everything training relies on."""
    data_dir = Path(data_dir)
    csv_path = data_dir / "FileList.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path} not found. --data must be the extracted folder that holds "
            "FileList.csv and the Videos folder."
        )
    files = pd.read_csv(csv_path, dtype={"FileName": str})
    missing_columns = {"FileName", "EF", "Split"} - set(files.columns)
    if missing_columns:
        raise ValueError(f"{csv_path} has no column(s) {sorted(missing_columns)}")

    files["Split"] = files["Split"].str.strip().str.upper()
    unknown = set(files["Split"].unique()) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown values in the Split column: {sorted(map(str, unknown))}")

    # One video per patient, so a repeated name would leak a patient between splits.
    names = files["FileName"].str.removesuffix(".avi")
    if names.duplicated().any():
        raise ValueError(f"Repeated FileName values, for example {names[names.duplicated()].iloc[0]}")

    ef = files["EF"]
    if ef.isna().any() or ef.min() < 0 or ef.max() > 100:
        raise ValueError("EF must be a percentage between 0 and 100 for every video")
    if ef.max() <= 1:
        raise ValueError("EF looks like a fraction (0 to 1). This code expects a percentage (0 to 100)")

    files["path"] = [str(data_dir / "Videos" / f"{name}.avi") for name in names]
    present = {p.name for p in (data_dir / "Videos").glob("*.avi")}
    missing = [name for name in names if f"{name}.avi" not in present]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(files)} videos are missing from {data_dir / 'Videos'}, "
            f"for example {missing[0]}.avi. Was the zip fully extracted?"
        )
    return files


def square(frame, size):
    """Cut the largest centered square out of a frame and resize it."""
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    frame = frame[top : top + side, left : left + side]
    if side == size:
        return frame
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)


def load_video(path, size=None):
    """Read a video into a uint8 RGB array of shape (channels, frames, height, width).

    With `size`, frames are cropped and resized to that square while reading. The dataset's
    videos are already 112 x 112, so only videos from elsewhere need it.
    """
    capture = cv2.VideoCapture(str(path))
    frames = []
    ok, frame = capture.read()
    while ok:
        frames.append(frame if size is None else square(frame, size))
        ok, frame = capture.read()
    capture.release()
    if not frames:
        raise ValueError(f"Could not read any frames from {path}")
    # OpenCV decodes to BGR; the Kinetics weights were trained on RGB.
    return np.stack(frames)[..., ::-1].transpose(3, 0, 1, 2)


def clip_span(length, period):
    """Number of consecutive video frames that one clip covers."""
    return (length - 1) * period + 1


def sample_clip(video, start, length=32, period=2):
    """Take `length` frames, every `period`-th one, padding short videos with black frames."""
    channels, frames, height, width = video.shape
    index = start + period * np.arange(length)
    inside = index < frames
    clip = np.zeros((channels, length, height, width), np.float32)
    clip[:, inside] = video[:, index[inside]]
    return clip


def spread_starts(frames, n_clips, length=32, period=2):
    """Start frames of `n_clips` clips spread evenly over the video. One clip is centered."""
    last = max(frames - clip_span(length, period), 0)
    if n_clips == 1:
        return np.array([last // 2])
    return np.linspace(0, last, n_clips).astype(int)


def normalize(clip, mean, std):
    """Standardize each color channel of a (channels, ...) array."""
    shape = (-1,) + (1,) * (clip.ndim - 1)
    mean = np.asarray(mean, np.float32).reshape(shape)
    std = np.asarray(std, np.float32).reshape(shape)
    return (clip - mean) / std


def channel_stats(paths, n_videos=128, seed=0):
    """Per-channel mean and std over all pixels of a random sample of videos.

    Pass training videos only, so nothing about VAL or TEST enters the model.
    """
    paths = list(paths)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(paths), min(n_videos, len(paths)), replace=False)
    count, total, total_sq = 0, np.zeros(3), np.zeros(3)
    for i in chosen:
        pixels = load_video(paths[i]).reshape(3, -1).astype(np.float64)
        count += pixels.shape[1]
        total += pixels.sum(1)
        total_sq += (pixels**2).sum(1)
    mean = total / count
    std = np.sqrt(total_sq / count - mean**2)
    if (std == 0).any():
        raise ValueError("The sampled videos are blank, so they cannot be normalized")
    return mean.tolist(), std.tolist()


def random_shift(clip, pad):
    """Pad every side by `pad` pixels and crop back at a random position (same for all frames)."""
    _, _, height, width = clip.shape
    padded = np.pad(clip, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    top, left = torch.randint(0, 2 * pad + 1, (2,)).tolist()
    return padded[:, :, top : top + height, left : left + width]


class RandomClips(Dataset):
    """Training data: one clip per video from a new random start on every access."""

    def __init__(self, files, mean, std, length=32, period=2, shift=12):
        self.paths = files["path"].tolist()
        self.ef = files["EF"].astype("float32").tolist()
        self.mean, self.std = mean, std
        self.length, self.period, self.shift = length, period, shift

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        video = load_video(self.paths[i])
        last = max(video.shape[1] - clip_span(self.length, self.period), 0)
        # torch's generator, because DataLoader gives each worker and epoch its own torch seed.
        start = torch.randint(0, last + 1, ()).item()
        clip = normalize(sample_clip(video, start, self.length, self.period), self.mean, self.std)
        if self.shift:
            clip = random_shift(clip, self.shift)
        return torch.from_numpy(np.ascontiguousarray(clip)), self.ef[i]


class SpreadClips(Dataset):
    """Evaluation data: a fixed set of clips spread over each video, shape (clips, C, T, H, W)."""

    def __init__(self, files, mean, std, n_clips=5, length=32, period=2):
        self.paths = files["path"].tolist()
        self.ef = files["EF"].astype("float32").tolist()
        self.mean, self.std = mean, std
        self.n_clips, self.length, self.period = n_clips, length, period

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        video = load_video(self.paths[i])
        starts = spread_starts(video.shape[1], self.n_clips, self.length, self.period)
        clips = [
            normalize(sample_clip(video, s, self.length, self.period), self.mean, self.std)
            for s in starts
        ]
        return torch.from_numpy(np.stack(clips)), self.ef[i]
