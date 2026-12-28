"""Draw the animated README figures as SVG files in docs/figures.

    python scripts/make_figures.py

The charts read the CSV files in results/. The heart is docs/figures/real-scan.gif, an openly
licensed ultrasound from Wikimedia Commons (credit in the README), not a dataset video.
Animation is plain CSS, which GitHub plays inside images, and stops for readers who have
asked their system for reduced motion.
"""

import base64
import csv
import io
import math
from pathlib import Path

from PIL import Image, ImageSequence

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
BEAT = 1.3  # seconds per heartbeat

THEMES = {
    "light": {
        "ink": "#191919", "muted": "#5f6672", "grid": "#e6e6e6", "blue": "#257de0", "pale": "#b6d5f8",
        "surface": "#ffffff", "box": "#f6f8fa", "edge": "#d0d7de",
    },
    "dark": {
        "ink": "#efefef", "muted": "#9ea7b3", "grid": "#2d333b", "blue": "#338ced", "pale": "#1d4a80",
        "surface": "#0d1117", "box": "#161b22", "edge": "#3d444d",
    },
}


def read(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def text(x, y, content, size, fill, anchor="start", weight=400, extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}" {extra}>{content}</text>'
    )


def document(width, height, label, css, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{label}" font-family="{FONT}">\n<style>{css}\n'
        f"@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; }} }}</style>\n{body}\n</svg>\n"
    )


# ---------------------------------------------------------------- the heart

# Where the fan of the ultrasound sits in the GIF. Everything outside it (logo, scale) is cut off.
CROP = (44, 10, 278, 210)
WIDTH, HEIGHT = CROP[2] - CROP[0], CROP[3] - CROP[1]
APEX, RADIUS, HALF_ANGLE = (117, 3), 193, 36.5


def scan_sprite():
    """All frames of the GIF stacked into one picture, which the figures scroll through.

    Returns the SVG definitions and the number of frames.
    """
    with Image.open(FIGURES / "real-scan.gif") as gif:
        frames = [frame.convert("L").crop(CROP) for frame in ImageSequence.Iterator(gif)]
    sheet = Image.new("L", (WIDTH, HEIGHT * len(frames)))
    for i, frame in enumerate(frames):
        sheet.paste(frame, (0, i * HEIGHT))
    data = io.BytesIO()
    sheet.save(data, "JPEG", quality=82)
    dx = RADIUS * math.sin(math.radians(HALF_ANGLE))
    dy = RADIUS * math.cos(math.radians(HALF_ANGLE))
    x, y = APEX
    fan = f"M{x} {y} L{x + dx:.1f} {y + dy:.1f} A{RADIUS} {RADIUS} 0 0 1 {x - dx:.1f} {y + dy:.1f} Z"
    definitions = (
        f'<defs><image id="scan" width="{WIDTH}" height="{sheet.height}" '
        f'href="data:image/jpeg;base64,{base64.b64encode(data.getvalue()).decode()}"/>'
        f'<clipPath id="fan"><path d="{fan}"/></clipPath></defs>'
    )
    return definitions, len(frames)


def scan_css(frames):
    return f"""
.scan {{ animation: scan {BEAT}s steps({frames}) infinite; }}
@keyframes scan {{ to {{ transform: translateY(-{frames * HEIGHT}px); }} }}"""


def beating_scan(x, y, height):
    """The moving ultrasound, `height` pixels tall."""
    return (
        f'<g transform="translate({x} {y}) scale({height / HEIGHT:.4f})"><g clip-path="url(#fan)">'
        f'<use class="scan" href="#scan"/></g></g>'
    )


def scan_frame(x, y, width, height, frame):
    """A still, narrow cut through the left side of the heart, like a frame on a film strip."""
    cut = 180 * width / height
    return (
        f'<svg x="{x}" y="{y}" width="{width}" height="{height}" '
        f'viewBox="{126 - cut / 2:.1f} {frame * HEIGHT + 12} {cut:.1f} 180"><use href="#scan"/></svg>'
    )


# ---------------------------------------------------------------- figures


def banner(results, scan, frames):
    best = results[-1]
    width_per_beat = 170
    wave = "h52 q8 -13 16 0 h12 l5 7 l9 -58 l10 74 l7 -23 h16 q14 -24 28 0 h15"
    trace = f"M-{width_per_beat} 0" + wave * 6
    css = scan_css(frames) + f"""
.ecg {{ animation: ecg {BEAT}s linear infinite; }}
@keyframes ecg {{ to {{ transform: translateX(-{width_per_beat}px); }} }}"""
    stats = [
        (72, f"{float(best['mae']):.2f} points", "average error"),
        (352, "1,277 videos", "it had never seen"),
        (606, "12 hours", "to train it"),
    ]
    body = f"""<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a1020"/>
<stop offset="1" stop-color="#13233f"/></linearGradient>
<clipPath id="card"><rect width="1280" height="420" rx="18"/></clipPath>
<linearGradient id="fade"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.25" stop-color="#fff"/>
<stop offset="0.85" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
<mask id="ends"><rect x="72" y="310" width="730" height="110" fill="url(#fade)"/></mask></defs>
<g clip-path="url(#card)"><rect width="1280" height="420" fill="url(#bg)"/>
{scan}{beating_scan(802, 14, 392)}
{text(72, 118, "Heart pumping strength", 50, "#ffffff", weight=700)}
{text(72, 160, "A neural network that watches a heart ultrasound and estimates", 21, "#b9c8df")}
{text(72, 189, "how much blood each beat pumps out. Trained on a 4 GB graphics card.", 21, "#b9c8df")}
"""
    for x, value, label in stats:
        body += text(x, 264, value, 34, "#ffffff", weight=700) + text(x, 292, label, 17, "#8fa6c6")
    body += f"""<g mask="url(#ends)"><g transform="translate(72 372)"><path class="ecg" d="{trace}" fill="none"
 stroke="#6db3ff" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></g></g></g>"""
    label = f"Heart pumping strength from ultrasound video: {best['mae']} points average error on 1,277 new videos"
    return document(1280, 420, label, css, body)


def explainer(t, scan, frames):
    """What EF means: a real heart, and the blood two example hearts pump out."""
    css = scan_css(frames)
    body = text(20, 32, "EF is the share of blood pumped out with each beat", 20, t["ink"], weight=600)
    body += f"""{scan}<rect x="20" y="54" width="330" height="270" rx="12" fill="#000"/>
{beating_scan(38, 62, 254)}
<path d="M264 98L228 150" stroke="#8cc4ff" stroke-width="2"/><circle cx="228" cy="150" r="4" fill="#8cc4ff"/>
{text(254, 88, "Left ventricle", 14, "#ffffff", weight=600)}"""
    for i, (ef, name) in enumerate([(60, "Healthy pump"), (25, "Weak pump")]):
        left, remaining = 400 + i * 310, 100 - ef
        css += f"""
.level{i} {{ transform-origin: 0 324px; animation: level{i} {BEAT}s ease-in-out infinite; }}
@keyframes level{i} {{ 0%, 12%, 100% {{ transform: scaleY(1); }} 45% {{ transform: scaleY({remaining / 100}); }} }}"""
        body += f"""{text(left, 82, f"EF {ef}%", 30, t["ink"], weight=700)}
{text(left, 105, name, 15, t["muted"])}
<rect x="{left}" y="124" width="54" height="200" rx="6" fill="{t["box"]}" stroke="{t["edge"]}"/>
<g class="level{i}"><rect x="{left}" y="124" width="54" height="200" rx="6" fill="{t["blue"]}"/></g>
{text(left + 70, 138, "100 ml when full", 15, t["muted"])}
{text(left + 70, 324 - 2 * remaining + 5, f"{remaining} ml after the squeeze", 15, t["muted"])}"""
    body += text(20, 350, "Real ultrasound. The volumes are examples, not measured from this heart.", 13, t["muted"])
    label = (
        "A real ultrasound of a beating heart with the left ventricle marked. A healthy example empties from 100 "
        "to 40 ml, an EF of 60%. A weak one from 100 to 75 ml, an EF of 25%."
    )
    return document(1000, 364, label, css, body)


def pipeline(t, scan, frames):
    cycle = 6
    css = scan_css(frames) + f"""
.window {{ animation: window {cycle}s infinite; }}
.guess, .pulse, .dot, .needle {{ animation-duration: {cycle}s; animation-iteration-count: infinite; }}
@keyframes window {{ 0%, 13% {{ transform: translateX(0); }} 17%, 30% {{ transform: translateX(24px); }}
 34%, 47% {{ transform: translateX(48px); }} 51%, 64% {{ transform: translateX(72px); }}
 68%, 96% {{ transform: translateX(96px); }} 100% {{ transform: translateX(0); }} }}
.pulse {{ animation-name: pulse; animation-duration: {cycle * 0.17:.2f}s; }}
@keyframes pulse {{ 0%, 60%, 100% {{ fill: {t["blue"]}; }} 25% {{ fill: #8cc4ff; }} }}
.dot {{ animation-name: dot; animation-duration: {cycle * 0.17:.2f}s; animation-timing-function: linear; }}
@keyframes dot {{ 0% {{ transform: translateX(0); opacity: 0; }} 20%, 80% {{ opacity: 1; }}
 100% {{ transform: translateX(34px); opacity: 0; }} }}
.needle {{ animation-name: needle; }}
@keyframes needle {{ 0% {{ stroke-dashoffset: 58; }} 76%, 97% {{ stroke-dashoffset: 0; }} 100% {{ stroke-dashoffset: 58; }} }}"""
    body = f"""{scan}<rect x="16" y="30" width="130" height="130" rx="10" fill="#000"/>
{beating_scan(15, 39, 112)}"""

    # The film strip, with a window that moves to each of the five clips.
    for i in range(7):
        body += scan_frame(204 + i * 24, 61, 22, 68, i * 3 % frames)
    body += f'<rect class="window" x="201" y="55" width="76" height="80" rx="6" fill="{t["blue"]}" fill-opacity="0.22" stroke="{t["blue"]}" stroke-width="3"/>'

    for i, (w, h) in enumerate([(10, 120), (13, 100), (17, 82), (22, 64), (30, 46)]):
        x = 436 + sum([10, 13, 17, 22, 30][:i]) + 7 * i
        body += (
            f'<rect class="pulse" style="animation-delay:{i * 0.09:.2f}s" x="{x}" y="{95 - h / 2}" width="{w}" '
            f'height="{h}" rx="3" fill="{t["blue"]}"/>'
        )

    # Five guesses appear one by one, around the average they are turned into.
    for i, offset in enumerate([-24, 14, -8, 26, -12]):
        start = 6 + 17 * i
        css += (
            f"\n.g{i} {{ animation-name: g{i}; }}\n@keyframes g{i} {{ 0%, {start}% {{ opacity: 0; }} "
            f"{start + 5}%, 97% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}"
        )
        body += f'<circle class="guess g{i}" cx="{648 + i * 24}" cy="{95 + offset}" r="7" fill="{t["blue"]}"/>'
    body += f'<path d="M634 94H758" stroke="{t["ink"]}" stroke-width="2" stroke-dasharray="6 4"/>'

    arc = "M832 118 A52 52 0 0 1 936 118"
    body += (
        f'<path d="{arc}" fill="none" stroke="{t["edge"]}" stroke-width="13" pathLength="100"/>'
        f'<path class="needle" d="{arc}" fill="none" stroke="{t["blue"]}" stroke-width="13" pathLength="100" '
        f'stroke-dasharray="58 200" stroke-dashoffset="0"/>'
        + text(884, 117, "EF %", 22, t["ink"], "middle", 700)
    )
    for x in (156, 384, 578, 776):
        body += (
            f'<path d="M{x} 95h36m-7 -6l7 6l-7 6" fill="none" stroke="{t["muted"]}" stroke-width="2"/>'
            f'<circle class="dot" cx="{x}" cy="95" r="4" fill="{t["blue"]}"/>'
        )
    captions = [
        (81, "Heart video", "one patient,", "any length"),
        (288, "Five clips", "32 frames each, spread", "over the whole video"),
        (496, "R(2+1)D-18", "learned from everyday", "videos, then hearts"),
        (696, "Average", "five guesses", "become one"),
        (884, "Ejection fraction", "percent of blood", "pumped out"),
    ]
    for x, title, *lines in captions:
        body += text(x, 192, title, 17, t["ink"], "middle", 600)
        for i, line in enumerate(lines):
            body += text(x, 214 + 18 * i, line, 14, t["muted"], "middle")
    label = "A heart video is cut into five clips. R(2+1)D-18 guesses the EF for each clip, and the guesses are averaged."
    return document(976, 246, label, css, body)


def chart_loop(name, start, end, hidden, shown):
    """Play a part of a chart between `start` and `end` percent of a 9 second loop, then hold it."""
    return f"""
.{name} {{ animation: {name} 9s ease-out infinite; }}
@keyframes {name} {{ 0%, {start}% {{ {hidden} }} {end}%, 96% {{ {shown} }} 100% {{ {hidden} }} }}"""


def training_chart(t, log, baseline):
    errors = [float(row["val_mae"]) for row in log]
    left, right, top, bottom, y_max = 44, 780, 92, 330, 10

    def x(epoch):
        return left + (epoch - 1) * (right - left) / (len(errors) - 1)

    def y(value):
        return bottom - value * (bottom - top) / y_max

    best = errors.index(min(errors)) + 1
    css = chart_loop("line", 0, 28, "stroke-dashoffset: 100;", "stroke-dashoffset: 0;")
    css += chart_loop("best", 26, 32, "opacity: 0;", "opacity: 1;")
    body = text(8, 28, "Most of the learning happens in the first few epochs", 19, t["ink"], weight=600)
    body += text(8, 52, "Average error in EF points on 1,288 validation videos, 3 clips each. Lower is better.", 14, t["muted"])
    for tick in range(0, y_max + 1, 2):
        body += f'<path d="M{left} {y(tick):.1f}H{right}" stroke="{t["grid"]}"/>'
        body += text(left - 12, y(tick) + 5, tick, 13, t["muted"], "end")
    for epoch in range(1, len(errors) + 1, 2):
        body += text(x(epoch), bottom + 23, epoch, 13, t["muted"], "middle")
    body += text((left + right) / 2, bottom + 46, "Epoch", 13, t["muted"], "middle")
    body += f'<path d="M{left} {y(baseline):.1f}H{right}" stroke="{t["muted"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
    body += text(right, y(baseline) + 19, f"Always guess the average: {baseline:.2f}", 14, t["muted"], "end")
    points = " ".join(f"{x(i):.1f},{y(e):.1f}" for i, e in enumerate(errors, 1))
    body += (
        f'<polyline class="line" points="{points}" pathLength="100" stroke-dasharray="100 100" fill="none" '
        f'stroke="{t["blue"]}" stroke-width="2.5" stroke-linejoin="round"/>'
    )
    body += (
        f'<g class="best"><circle cx="{x(best):.1f}" cy="{y(errors[best - 1]):.1f}" r="6" fill="{t["blue"]}" '
        f'stroke="{t["surface"]}" stroke-width="2"/>'
        + text(x(best), y(errors[best - 1]) - 11, f"Best: {errors[best - 1]:.2f} at epoch {best}", 14, t["ink"], "middle", 600)
        + "</g>"
    )
    label = f"Validation error falls from {errors[0]} to {min(errors)} EF points over {len(errors)} epochs."
    return document(800, 388, label, css, body)


def results_chart(t, results):
    left, scale, css = 220, 52, ""
    cut = 100 * (1 - float(results[-1]["mae"]) / float(results[0]["mae"]))
    body = text(8, 28, f"The model cuts the error by {cut:.0f}%", 19, t["ink"], weight=600)
    body += text(8, 52, "Average error in EF points on 1,277 test videos the model had never seen. Shorter is better.", 14, t["muted"])
    for i, row in enumerate(results):
        top, value, final = 78 + i * 42, float(row["mae"]), i == len(results) - 1
        css += chart_loop(f"bar{i}", 2 + 3 * i, 14 + 3 * i, "transform: scaleX(0);", "transform: scaleX(1);")
        css += f"\n.bar{i} {{ transform-origin: {left}px 0; }}"
        css += chart_loop(f"num{i}", 13 + 3 * i, 17 + 3 * i, "opacity: 0;", "opacity: 1;")
        weight, end = 600 if final else 400, left + value * scale
        body += text(left - 14, top + 16, row["predictor"], 14, t["ink"], "end", weight)
        body += (
            f'<path class="bar{i}" d="M{left} {top}H{end - 4:.1f}q4 0 4 4v14q0 4 -4 4H{left}Z" '
            f'fill="{t["blue"] if final else t["pale"]}"/>'
        )
        body += text(end + 10, top + 16, f"{value:.2f}", 14, t["ink"], weight=weight, extra=f'class="num{i}"')
    body += f'<path d="M{left} 70V{78 + len(results) * 42 - 12}" stroke="{t["edge"]}"/>'
    label = "Average error: " + ", ".join(f"{r['predictor'].lower()} {r['mae']}" for r in results)
    return document(800, 206, label, css, body)


def main():
    validation, test, log = read("validation.csv"), read("test.csv"), read("training_log.csv")
    scan = scan_sprite()
    figures = {"banner": banner(test, *scan)}
    for mode, theme in THEMES.items():
        figures[f"what-is-ef-{mode}"] = explainer(theme, *scan)
        figures[f"pipeline-{mode}"] = pipeline(theme, *scan)
        figures[f"training-{mode}"] = training_chart(theme, log, float(validation[0]["mae"]))
        figures[f"results-{mode}"] = results_chart(theme, test)
    for name, content in figures.items():
        (FIGURES / f"{name}.svg").write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
