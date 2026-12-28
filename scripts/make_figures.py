"""Draw the animated README figures as SVG files in docs/figures.

    python scripts/make_figures.py

The charts read the CSV files in results/. The hearts are drawings, not patient scans.
Animation is plain CSS, which GitHub plays inside images, and stops for readers who have
asked their system for reduced motion.
"""

import csv
import math
from pathlib import Path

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


def heart_css(name, ef):
    """The ventricles shrink and the atria fill, then the reverse."""
    smallest = (1 - ef / 100) ** (1 / 3)  # volume scales with the cube of the length
    wave = f"animation-duration:{BEAT}s;animation-iteration-count:infinite;animation-timing-function:ease-in-out;"
    atria = 1 + (1 - smallest) * 0.55
    swing = 34 + 60 * (1 - smallest)
    return f"""
.{name}-v {{ transform-origin: 32px 212px; animation-name: {name}-v; {wave} }}
.{name}-r {{ transform-origin: -46px 212px; animation-name: {name}-v; {wave} }}
.{name}-a {{ transform-origin: 38px 224px; animation-name: {name}-a; {wave} }}
.{name}-b {{ transform-origin: -44px 224px; animation-name: {name}-a; {wave} }}
.{name}-l {{ animation-name: {name}-l; {wave} }}
.{name}-m {{ animation-name: {name}-m; {wave} }}
@keyframes {name}-v {{ 0%, 12%, 100% {{ transform: scale(1); }} 45% {{ transform: scale({smallest:.3f}); }} }}
@keyframes {name}-a {{ 0%, 12%, 100% {{ transform: scale({2 - atria:.3f}); }} 45% {{ transform: scale({atria:.3f}); }} }}
@keyframes {name}-l {{ 0%, 48% {{ transform: rotate(0); }} 62%, 82% {{ transform: rotate(-{swing:.0f}deg); }}
  100% {{ transform: rotate(0); }} }}
@keyframes {name}-m {{ 0%, 48% {{ transform: rotate(0); }} 62%, 82% {{ transform: rotate({swing:.0f}deg); }}
  100% {{ transform: rotate(0); }} }}"""


LEFT_VENTRICLE = "M34 64 C62 66 82 120 80 172 C79 194 76 206 70 212 L4 212 C-2 196 -2 160 4 124 C10 88 20 64 34 64 Z"
RIGHT_VENTRICLE = "M-20 104 C-14 130 -16 180 -14 212 L-70 212 C-84 190 -74 150 -52 124 C-40 110 -26 100 -20 104 Z"
LEFT_ATRIUM = "M8 224 L68 224 C84 240 82 286 60 298 C40 306 16 302 6 288 C-2 272 0 240 8 224 Z"
RIGHT_ATRIUM = "M-70 224 L-18 224 C-10 242 -12 278 -26 290 C-46 300 -72 292 -80 272 C-84 252 -80 236 -70 224 Z"


def fan(radius, half_angle=39):
    dx, dy = radius * math.sin(math.radians(half_angle)), radius * math.cos(math.radians(half_angle))
    return f"M0 0 L{dx:.1f} {dy:.1f} A{radius} {radius} 0 0 1 {-dx:.1f} {dy:.1f} Z"


def heart(name, place, texture=True):
    """A four-chamber view as ultrasound shows it: apex on top, left ventricle on the right."""
    cavity = 'fill="#050a14"'
    leaflet = 'fill="none" stroke="#dcebff" stroke-width="3.5" stroke-linecap="round"'
    speckle = f'<path d="{fan(335)}" filter="url(#{name}-speckle)" opacity="0.55"/>' if texture else ""
    halo = "".join(
        f'<g class="{name}-{c}"><path d="{d}"/></g>'
        for c, d in [("v", LEFT_VENTRICLE), ("r", RIGHT_VENTRICLE), ("a", LEFT_ATRIUM), ("b", RIGHT_ATRIUM)]
    )
    return f"""<defs>
<clipPath id="{name}-fan"><path d="{fan(335)}"/></clipPath>
<radialGradient id="{name}-tissue" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="335">
<stop offset="0" stop-color="#6d8db5"/><stop offset="0.55" stop-color="#35506f"/><stop offset="1" stop-color="#14233a"/>
</radialGradient>
<filter id="{name}-speckle" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise"
 baseFrequency="0.10 0.22" numOctaves="3" seed="4"/><feColorMatrix values="0 0 0 0 0.75  0 0 0 0 0.87  0 0 0 0 1
 2.6 0 0 0 -1.05"/><feComposite in2="SourceGraphic" operator="in"/></filter>
<filter id="{name}-soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="2.2"/></filter>
</defs>
<g transform="{place}"><g clip-path="url(#{name}-fan)">
<path d="{fan(335)}" fill="url(#{name}-tissue)"/>{speckle}
<g fill="none" stroke="#a9c9f0" stroke-width="17" stroke-linejoin="round" opacity="0.5" filter="url(#{name}-soft)">{halo}</g>
<g {cavity} filter="url(#{name}-soft)">{halo}</g>
<g class="{name}-v"><path d="{LEFT_VENTRICLE}" fill="#338ced" fill-opacity="0.16" stroke="#6db3ff" stroke-width="3"/></g>
<g transform="translate(4 216)"><path class="{name}-m" d="M0 0 Q16 -1 31 6" {leaflet}/></g>
<g transform="translate(72 216)"><path class="{name}-l" d="M0 0 Q-18 -1 -35 6" {leaflet}/></g>
<g transform="translate(-72 216)"><path class="{name}-m" d="M0 0 Q14 -1 27 5" {leaflet}/></g>
<g transform="translate(-16 216)"><path class="{name}-l" d="M0 0 Q-14 -1 -27 5" {leaflet}/></g>
</g></g>"""


# ---------------------------------------------------------------- figures


def banner(results):
    best = results[-1]
    width_per_beat = 170
    wave = "h52 q8 -13 16 0 h12 l5 7 l9 -58 l10 74 l7 -23 h16 q14 -24 28 0 h15"
    trace = f"M-{width_per_beat} 0" + wave * 6
    css = heart_css("b", 60) + f"""
.ecg {{ animation: ecg {BEAT}s linear infinite; }}
@keyframes ecg {{ to {{ transform: translateX(-{width_per_beat}px); }} }}"""
    stats = [
        (72, f"{float(best['mae']):.2f} points", "average error"),
        (352, "1,288 videos", "used to check it"),
        (606, "12 hours", "to train it"),
    ]
    body = f"""<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a1020"/>
<stop offset="1" stop-color="#13233f"/></linearGradient>
<clipPath id="card"><rect width="1280" height="420" rx="18"/></clipPath>
<linearGradient id="fade"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.25" stop-color="#fff"/>
<stop offset="0.85" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
<mask id="ends"><rect x="72" y="310" width="730" height="110" fill="url(#fade)"/></mask></defs>
<g clip-path="url(#card)"><rect width="1280" height="420" fill="url(#bg)"/>
{heart("b", "translate(1015 22) scale(1.13)")}
{text(72, 118, "Heart pumping strength", 50, "#ffffff", weight=700)}
{text(72, 160, "A neural network that watches a heart ultrasound and estimates", 21, "#b9c8df")}
{text(72, 189, "how much blood each beat pumps out. Trained on a 4 GB graphics card.", 21, "#b9c8df")}
"""
    for x, value, label in stats:
        body += text(x, 264, value, 34, "#ffffff", weight=700) + text(x, 292, label, 17, "#8fa6c6")
    body += f"""<g mask="url(#ends)"><g transform="translate(72 372)"><path class="ecg" d="{trace}" fill="none"
 stroke="#6db3ff" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></g></g></g>"""
    label = f"Heart pumping strength from ultrasound video: {best['mae']} points average error on 1,288 validation videos"
    return document(1280, 420, label, css, body)


def explainer(t):
    """What EF means: a strong and a weak heart, each with the blood it holds."""
    css, body = "", text(20, 32, "EF is the share of blood pumped out with each beat", 20, t["ink"], weight=600)
    for i, (ef, name) in enumerate([(60, "Healthy pump"), (25, "Weak pump")]):
        left, key = 20 + i * 530, "sw"[i]
        remaining = 100 - ef
        css += heart_css(key, ef) + f"""
.{key}-level {{ transform-origin: 0 282px; animation: {key}-level {BEAT}s ease-in-out infinite; }}
@keyframes {key}-level {{ 0%, 12%, 100% {{ transform: scaleY(1); }} 45% {{ transform: scaleY({remaining / 100}); }} }}"""
        body += f"""<g transform="translate({left} 54)">
<defs><clipPath id="{key}-tile"><rect width="250" height="250" rx="12"/></clipPath></defs>
<g clip-path="url(#{key}-tile)"><rect width="250" height="250" fill="#050a14"/>
{heart(key, "translate(125 6) scale(0.71)")}</g></g>
<rect x="{left + 272}" y="82" width="34" height="200" rx="6" fill="{t["box"]}" stroke="{t["edge"]}"/>
<g class="{key}-level"><rect x="{left + 272}" y="82" width="34" height="200" rx="6" fill="{t["blue"]}"/></g>
{text(left + 322, 90, "100 ml when full", 15, t["muted"])}
{text(left + 322, 282 - 2 * remaining + 5, f"{remaining} ml after the squeeze", 15, t["muted"])}"""
        middle = 190 if ef == 60 else 232
        body += text(left + 322, middle + (0 if ef == 25 else -50), f"EF {ef}%", 30, t["ink"], weight=700)
        body += text(left + 322, middle + (22 if ef == 25 else -28), name, 15, t["muted"])
    body += text(20, 330, "Drawings with example volumes, not patient scans.", 13, t["muted"])
    label = "Two beating hearts. One empties from 100 to 40 ml, an EF of 60%. The other from 100 to 75 ml, an EF of 25%."
    return document(1060, 344, label, css, body)


def pipeline(t):
    cycle = 6
    css = heart_css("p", 58) + f"""
.window {{ animation: window {cycle}s infinite; }}
.guess, .pulse, .dot, .needle {{ animation-duration: {cycle}s; animation-iteration-count: infinite; }}
@keyframes window {{ 0%, 13% {{ transform: translateX(0); }} 17%, 30% {{ transform: translateX(28px); }}
 34%, 47% {{ transform: translateX(56px); }} 51%, 64% {{ transform: translateX(84px); }}
 68%, 96% {{ transform: translateX(112px); }} 100% {{ transform: translateX(0); }} }}
.pulse {{ animation-name: pulse; animation-duration: {cycle * 0.17:.2f}s; }}
@keyframes pulse {{ 0%, 60%, 100% {{ fill: {t["blue"]}; }} 25% {{ fill: #8cc4ff; }} }}
.dot {{ animation-name: dot; animation-duration: {cycle * 0.17:.2f}s; animation-timing-function: linear; }}
@keyframes dot {{ 0% {{ transform: translateX(0); opacity: 0; }} 20%, 80% {{ opacity: 1; }}
 100% {{ transform: translateX(34px); opacity: 0; }} }}
.needle {{ animation-name: needle; }}
@keyframes needle {{ 0% {{ stroke-dashoffset: 58; }} 76%, 97% {{ stroke-dashoffset: 0; }} 100% {{ stroke-dashoffset: 58; }} }}"""
    body = f"""<defs><clipPath id="tile"><rect width="130" height="130" rx="10"/></clipPath></defs>
<g transform="translate(16 30)"><g clip-path="url(#tile)"><rect width="130" height="130" fill="#050a14"/>
{heart("p", "translate(65 2) scale(0.375)", texture=False)}</g></g>"""

    # The film strip, with a window that moves to each of the five clips.
    for i in range(12):
        x, squeeze = 204 + i * 14, 0.80 + 0.20 * math.cos(2 * math.pi * i / 6)
        body += (
            f'<rect x="{x}" y="62" width="12" height="66" rx="2" fill="#0b1526"/>'
            f'<ellipse cx="{x + 6}" cy="95" rx="{3.6 * squeeze:.2f}" ry="{19 * squeeze:.2f}" fill="#6db3ff"/>'
        )
    body += f'<rect class="window" x="201" y="55" width="60" height="80" rx="6" fill="{t["blue"]}" fill-opacity="0.22" stroke="{t["blue"]}" stroke-width="3"/>'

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
    body += text(8, 52, "Average error in EF points on 1,288 validation videos. Shorter is better.", 14, t["muted"])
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
    FIGURES.mkdir(parents=True, exist_ok=True)
    results, log = read("validation.csv"), read("training_log.csv")
    figures = {"banner": banner(results)}
    for mode, theme in THEMES.items():
        figures[f"what-is-ef-{mode}"] = explainer(theme)
        figures[f"pipeline-{mode}"] = pipeline(theme)
        figures[f"training-{mode}"] = training_chart(theme, log, float(results[0]["mae"]))
        figures[f"results-{mode}"] = results_chart(theme, results)
    for name, content in figures.items():
        (FIGURES / f"{name}.svg").write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
