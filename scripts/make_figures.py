"""Draw the README figures. Uses no patient data: the hearts are simulated.

    python scripts/make_figures.py
"""

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
BASELINE = 9.18  # validation MAE of always predicting the average training EF

SURFACE, INK, MUTED, GRID, BLUE = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"
STYLE = 'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"'


def text(x, y, content, size=13, fill=MUTED, anchor="start", weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{content}</text>'
    )


def svg(width, height, title, parts):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" {STYLE}><title>{title}</title>'
        f'<rect width="{width}" height="{height}" rx="8" fill="{SURFACE}"/>' + "".join(parts) + "</svg>\n"
    )


def training_chart():
    with open(ROOT / "results" / "training_log.csv", newline="") as f:
        errors = [float(row["val_mae"]) for row in csv.DictReader(f)]
    left, right, top, bottom, y_max = 52, 610, 84, 340, 10

    def x(epoch):
        return left + (epoch - 1) * (right - left) / (len(errors) - 1)

    def y(value):
        return bottom - value * (bottom - top) / y_max

    parts = [
        text(24, 34, "Validation error during training", 17, INK, weight=600),
        text(24, 56, "Mean absolute error in EF points, 1,288 videos, 3 clips each. Lower is better."),
    ]
    for tick in range(0, y_max + 1, 2):
        parts.append(f'<path d="M{left} {y(tick):.1f}H{right}" stroke="{GRID}"/>')
        parts.append(text(left - 10, y(tick) + 4, tick, 12, anchor="end"))
    for epoch in range(1, len(errors) + 1, 2):
        parts.append(text(x(epoch), bottom + 20, epoch, 12, anchor="middle"))
    parts.append(text((left + right) / 2, bottom + 42, "Epoch", 12, anchor="middle"))

    parts.append(
        f'<path d="M{left} {y(BASELINE):.1f}H{right}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    parts.append(text(right, y(BASELINE) + 18, f"Always guessing the average: {BASELINE}", anchor="end"))
    points = " ".join(f"{x(i):.1f},{y(e):.1f}" for i, e in enumerate(errors, 1))
    parts.append(f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    best = int(np.argmin(errors)) + 1
    parts.append(
        f'<circle cx="{x(best):.1f}" cy="{y(errors[best - 1]):.1f}" r="5" fill="{BLUE}" '
        f'stroke="{SURFACE}" stroke-width="2"/>'
    )
    parts.append(
        text(x(best), y(errors[best - 1]) + 24, f"Best: {errors[best - 1]:.2f}", 13, INK, "middle", 600)
    )
    return svg(640, 400, "Validation error by epoch, compared with always guessing the average", parts)


def pipeline_diagram():
    steps = [
        ("Heart video", "about 50 frames", "per second"),
        ("Clips", "32 frames each,", "every 2nd frame"),
        ("R(2+1)D-18", "pretrained on", "Kinetics-400"),
        ("Average", "one EF per clip,", "then the mean"),
        ("EF", "one percentage", "per video"),
    ]
    box, gap, top = 144, 28, 24
    parts = []
    for i, (name, *lines) in enumerate(steps):
        left = 20 + i * (box + gap)
        middle = left + box / 2
        model = name.startswith("R(")
        parts.append(
            f'<rect x="{left}" y="{top}" width="{box}" height="92" rx="8" '
            f'fill="{"#cce3fd" if model else "#f5f5f5"}" stroke="{BLUE if model else "#cccccc"}"/>'
        )
        parts.append(text(middle, top + 32, name, 16, INK, "middle", 600))
        for j, line in enumerate(lines):
            parts.append(text(middle, top + 55 + 18 * j, line, 13, "#4d4d4d", "middle"))
        if i:
            tip = left - 4
            parts.append(
                f'<path d="M{left - gap + 4} {top + 46}H{tip}m-6 -5l6 5l-6 5" '
                f'fill="none" stroke="{MUTED}" stroke-width="1.5"/>'
            )
    width = 40 + len(steps) * box + (len(steps) - 1) * gap
    return svg(width, 140, "Video, clips, R(2+1)D-18, average over clips, ejection fraction", parts)


def simulated_heart(ef, phase, size, speckle):
    """One frame: a dark ventricle in a fan of bright speckle, at `phase` (0 to 1) of the beat."""
    smallest = (1 - ef / 100) ** (1 / 3)  # volume scales with the cube of the length
    scale = smallest + (1 - smallest) * (1 + np.cos(2 * np.pi * phase)) / 2
    fan = np.zeros((size, size), np.float32)
    cv2.ellipse(fan, (size // 2, 6), (size - 16, size - 16), 0, 52, 128, 1.0, -1, cv2.LINE_AA)
    center = (size / 2, size * 0.52)

    def oval(width, height):
        mask = np.zeros((size, size), np.float32)
        cv2.ellipse(mask, (center, (width, height), 0.0), 1.0, -1, cv2.LINE_AA)
        return cv2.GaussianBlur(mask, (0, 0), 3)

    cavity = oval(size * 0.30 * scale, size * 0.52 * scale)
    wall = oval(size * 0.30 * scale + 34, size * 0.52 * scale + 34)
    brightness = 75 + 85 * wall
    image = brightness * speckle * fan * (1 - 0.88 * cavity)
    return image.clip(0, 255).astype(np.uint8)


def heart_gif(path, frames=20, size=300):
    rng = np.random.default_rng(0)
    speckle = 0.65 + 0.35 * cv2.GaussianBlur(rng.exponential(1, (size, size)).astype(np.float32), (0, 0), 1.1)
    large, small = ImageFont.load_default(19), ImageFont.load_default(14)
    images = []
    for i in range(frames):
        canvas = Image.new("L", (2 * size, size + 92), 0)
        draw = ImageDraw.Draw(canvas)
        for column, (ef, label) in enumerate([(60, "EF 60%: strong pump"), (25, "EF 25%: weak pump")]):
            canvas.paste(Image.fromarray(simulated_heart(ef, i / frames, size, speckle)), (column * size, 40))
            draw.text((column * size + size / 2, 24), label, 255, large, anchor="mm")
        draw.text((size, size + 68), "Simulated animation, not patient scans", 170, small, anchor="mm")
        images.append(canvas.quantize(32))
    images[0].save(path, save_all=True, append_images=images[1:], duration=50, loop=0, optimize=False)


def main():
    DOCS.mkdir(exist_ok=True)
    (DOCS / "training.svg").write_text(training_chart(), encoding="utf-8")
    (DOCS / "pipeline.svg").write_text(pipeline_diagram(), encoding="utf-8")
    heart_gif(DOCS / "hearts.gif")


if __name__ == "__main__":
    main()
