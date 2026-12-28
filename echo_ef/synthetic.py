"""Make a small fake dataset in the EchoNet-Dynamic layout, to test the code without real data.

    python -m echo_ef.synthetic --out synthetic_data

Each video shows a dark, beating ellipse in noisy bright tissue. Its size change sets the EF.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def beating_heart(ef, frames, size, rng):
    """uint8 frames (T, H, W, 3) of an ellipse whose implied volume drops by `ef` percent."""
    smallest = (1 - ef / 100) ** (1 / 3)  # volume scales with the cube of the length
    beat = rng.uniform(25, 45)  # frames per heartbeat
    phase = 2 * np.pi * (np.arange(frames) / beat + rng.random())
    scales = smallest + (1 - smallest) * (1 + np.cos(phase)) / 2
    axes = size * rng.uniform(0.18, 0.22), size * rng.uniform(0.28, 0.34)
    center = size * (0.5 + rng.uniform(-0.05, 0.05, 2))
    video = []
    for scale in scales:
        image = np.full((size, size), 130, np.float32)
        box = (tuple(map(float, center)), (2 * axes[0] * scale, 2 * axes[1] * scale), 0.0)
        cv2.ellipse(image, box, 20, -1)
        image += rng.normal(0, 12, image.shape)
        video.append(np.repeat(image.clip(0, 255).astype(np.uint8)[..., None], 3, 2))
    return np.stack(video)


def write_video(path, frames, fps=50):
    height, width = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not write {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def make_dataset(out, train=40, val=10, test=10, size=112, min_frames=40, max_frames=150, seed=0):
    """Write Videos/ and FileList.csv. Some videos are shorter than one clip on purpose."""
    out, rng = Path(out), np.random.default_rng(seed)
    if (out / "FileList.csv").exists():
        raise FileExistsError(f"{out} already holds a dataset")
    (out / "Videos").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, split in enumerate(["TRAIN"] * train + ["VAL"] * val + ["TEST"] * test):
        name, ef = f"FAKE{i:05d}", rng.uniform(15, 80)
        frames = int(rng.integers(min_frames, max_frames + 1))
        write_video(out / "Videos" / f"{name}.avi", beating_heart(ef, frames, size, rng))
        rows.append(
            {
                "FileName": name, "EF": ef, "ESV": 100 - ef, "EDV": 100.0, "FrameHeight": size,
                "FrameWidth": size, "FPS": 50, "NumberOfFrames": frames, "Split": split,
            }
        )
    pd.DataFrame(rows).to_csv(out / "FileList.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="synthetic_data")
    p.add_argument("--train", type=int, default=40)
    p.add_argument("--val", type=int, default=10)
    p.add_argument("--test", type=int, default=10)
    p.add_argument("--size", type=int, default=112)
    args = p.parse_args()
    make_dataset(args.out, args.train, args.val, args.test, args.size)
    print(f"Wrote {args.train + args.val + args.test} fake videos to {args.out}")


if __name__ == "__main__":
    main()
