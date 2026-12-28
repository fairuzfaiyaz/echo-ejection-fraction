"""Demo: choose a heart ultrasound video and see the predicted ejection fraction.

    python -m echo_ef.app

It opens in your browser but runs only on this computer. Nothing is uploaded anywhere.
"""

import argparse
import os
import tempfile
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # set before gradio loads
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image

from echo_ef.data import clip_span, load_video, normalize, sample_clip, spread_starts
from echo_ef.engine import pick_device
from echo_ef.model import load_checkpoint

SIZE = 112  # frame size of the training videos
N_CLIPS = 5
ORANGE = np.array([244, 114, 48], np.float32)


class Predictor:
    def __init__(self, checkpoint, device):
        self.device = device
        self.model, state = load_checkpoint(checkpoint, device)
        self.mean, self.std = state["mean"], state["std"]
        self.length, self.period = state["config"]["length"], state["config"]["period"]
        # Written by echo_ef.evaluate. Someone who only downloaded the model won't have it.
        predictions = Path(checkpoint).parent / "val_predictions.csv"
        self.validation = pd.read_csv(predictions) if predictions.is_file() else None

    def clip(self, video, start):
        clip = normalize(sample_clip(video, start, self.length, self.period), self.mean, self.std)
        return torch.from_numpy(clip)[None].to(self.device)

    @torch.inference_mode()
    def guesses(self, video):
        """One EF per clip, for clips spread over the video."""
        starts = spread_starts(video.shape[1], N_CLIPS, self.length, self.period)
        return [self.model(self.clip(video, start)).item() for start in starts]

    def influence(self, video):
        """Grad-CAM on the middle clip: frames (T, H, W) and how much each spot affects the EF (0 to 1)."""
        start = int(spread_starts(video.shape[1], 1, self.length, self.period)[0])
        kept = {}
        hook = self.model.net.layer4.register_forward_hook(lambda _, __, out: kept.update(features=out))
        try:
            ef = self.model(self.clip(video, start))
        finally:
            hook.remove()
        features = kept["features"]
        gradient = torch.autograd.grad(ef.sum(), features)[0]
        heat = (gradient.mean((2, 3, 4), keepdim=True) * features).sum(1, keepdim=True).abs()
        heat = torch.nn.functional.interpolate(heat.detach(), (self.length, SIZE, SIZE), mode="trilinear")
        heat = (heat / heat.max().clamp_min(1e-8))[0, 0].cpu().numpy()
        frames = sample_clip(video, start, self.length, self.period)[0]
        real = min(self.length, int(np.ceil((video.shape[1] - start) / self.period)))  # leave out padding
        return frames[:real], heat[:real]

    def usual_error(self, ef):
        """The error that 8 in 10 of the 100 most similar validation predictions stayed within."""
        if self.validation is None:
            return None
        near = self.validation.loc[(self.validation.predicted - ef).abs().nsmallest(100).index]
        return float((near.predicted - near.EF).abs().quantile(0.8))


def save_animation(frames, heat, path, scale=3):
    """A looping GIF: the video on the left, the same video with the influence in orange on the right."""
    images = []
    for frame, spots in zip(frames, heat, strict=True):
        plain = np.repeat(frame[..., None], 3, 2)
        alpha = 0.65 * spots[..., None]
        both = np.hstack([plain, plain * (1 - alpha) + ORANGE * alpha]).clip(0, 255).astype(np.uint8)
        size = (both.shape[1] * scale, both.shape[0] * scale)
        images.append(Image.fromarray(cv2.resize(both, size, interpolation=cv2.INTER_CUBIC)))
    images[0].save(path, save_all=True, append_images=images[1:], duration=60, loop=0)


def meaning(ef):
    if ef >= 50:
        return "in the range doctors usually call **preserved** (50% or more)"
    if ef > 40:
        return "in the range doctors usually call **mildly reduced** (41% to 49%)"
    return "in the range doctors usually call **reduced** (40% or less)"


def load_known(data_dir):
    """The dataset's measured EFs by file name, if the dataset is on this computer."""
    path = Path(data_dir) / "FileList.csv"
    if not path.is_file():
        return None
    files = pd.read_csv(path, dtype={"FileName": str})
    files["FileName"] = files["FileName"].str.removesuffix(".avi")
    files["Split"] = files["Split"].str.upper()
    return files.set_index("FileName")


def describe(guesses, usual_error, frames, needed, known):
    """The result as Markdown. `known` is the video's row in FileList.csv, or None."""
    ef = float(np.mean(guesses))
    lines = [f"# EF {ef:.0f}%", f"This is {meaning(round(ef))}."]
    if known is not None:
        lines.append(f"**Measured by experts: {known.EF:.0f}%.** The model is off by {abs(ef - known.EF):.1f} points.")
        if known.Split != "TEST":
            use = "trained on" if known.Split == "TRAIN" else "was chosen with"
            lines.append(f"The model {use} this video, so this isn't a fair test. Try one from the test set.")
    if usual_error is not None:
        lines.append(f"On similar validation videos, 8 in 10 predictions were within {usual_error:.0f} points.")
    if frames > needed:
        lines.append("The five clips gave " + ", ".join(f"{g:.0f}%" for g in guesses) + ". The result is their average.")
    if frames < needed:
        lines.append(f"**Short video:** it has {frames} frames and the model wants {needed}, so trust this result less.")
    return "\n\n".join(lines)


def build(predictor, data_dir):
    known = load_known(data_dir)
    videos = Path(data_dir) / "Videos"
    workspace = tempfile.TemporaryDirectory(prefix="echo_ef_")  # deleted when the app stops

    def predict(path):
        if not path:
            raise gr.Error("Choose a video first.")
        try:
            video = load_video(path, SIZE)
        except ValueError as error:
            raise gr.Error("This file couldn't be read. Use an AVI, MP4, MOV or GIF video.") from error
        guesses = predictor.guesses(video)
        name = Path(path).stem
        row = known.loc[name] if known is not None and name in known.index else None
        needed = clip_span(predictor.length, predictor.period)
        report = describe(guesses, predictor.usual_error(np.mean(guesses)), video.shape[1], needed, row)
        animation = str(Path(workspace.name) / "result.gif")
        save_animation(*predictor.influence(video), animation)
        return report, animation

    def random_test_video():
        name = known.index[known.Split == "TEST"].to_series().sample(1).iloc[0]
        return str(videos / f"{name}.avi")

    with gr.Blocks(title="Heart pumping strength", analytics_enabled=False, delete_cache=(600, 600)) as demo:
        gr.Markdown(
            "# Heart pumping strength from an ultrasound video\n"
            "Choose a video of the **apical four-chamber view**, the one that shows all four chambers with the tip of "
            "the heart on top. The model estimates the ejection fraction (EF): the share of blood pumped out with "
            "each beat.\n\n"
            "This is a research demo, not a medical device. Don't use it to make decisions about anyone's health. "
            "It learned from one hospital's videos, so expect larger errors on videos from elsewhere."
        )
        with gr.Row():
            with gr.Column(scale=2):
                video = gr.File(label="Heart video", file_types=[".avi", ".mp4", ".mov", ".gif"], type="filepath")
                button = gr.Button("Predict EF", variant="primary")
                if known is not None and videos.is_dir():
                    lucky = gr.Button("Try a random test video")
                report = gr.Markdown()
            with gr.Column(scale=3):
                animation = gr.Image(
                    label="Left: what the model sees. Right: where it looked, stronger orange means more influence",
                    type="filepath", interactive=False, buttons=["fullscreen", "download"],
                )  # no share button: it would upload the video
        button.click(predict, video, [report, animation], api_name="predict")
        if known is not None and videos.is_dir():
            lucky.click(random_test_video, None, video, api_name=False).then(
                predict, video, [report, animation], api_name=False
            )
    return demo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="runs/ef/best.pt")
    p.add_argument("--data", default="data/EchoNet-Dynamic", help="optional: adds test videos with known answers")
    p.add_argument("--cpu", action="store_true", help="leave the GPU free")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not Path(args.checkpoint).is_file():
        raise SystemExit(f"No trained model at {args.checkpoint}. Train one, or download best.pt from the release page.")
    predictor = Predictor(args.checkpoint, pick_device("cpu" if args.cpu else None))
    # 127.0.0.1 and share=False keep the app on this computer.
    build(predictor, args.data).launch(
        server_name="127.0.0.1", share=False, inbrowser=not args.no_browser, footer_links=[]
    )


if __name__ == "__main__":
    main()
