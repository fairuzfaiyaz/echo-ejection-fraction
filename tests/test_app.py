import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from echo_ef.app import Predictor, describe, load_known, save_animation
from echo_ef.data import load_video
from echo_ef.model import EFModel
from echo_ef.synthetic import make_dataset, write_video


@pytest.fixture
def predictor(tmp_path):
    torch.manual_seed(0)
    state = {
        "model": EFModel(pretrained=False, ef_mean=55, ef_std=12).state_dict(),
        "mean": [30.0] * 3, "std": [50.0] * 3, "config": {"length": 8, "period": 2},
    }
    torch.save(state, tmp_path / "best.pt")
    ef = np.linspace(20, 80, 200)
    pd.DataFrame({"FileName": "x", "EF": ef, "predicted": ef + 4}).to_csv(tmp_path / "val_predictions.csv")
    return Predictor(tmp_path / "best.pt", torch.device("cpu"))


def test_any_frame_size_becomes_the_training_size(tmp_path):
    frames = np.zeros((5, 120, 200, 3), np.uint8)
    frames[:, :, 40:160] = 200  # the centered square is bright, the sides are black
    write_video(tmp_path / "wide.avi", frames)
    video = load_video(tmp_path / "wide.avi", 112)
    assert video.shape == (3, 5, 112, 112) and video[..., 5:-5].min() > 150


@pytest.mark.parametrize("frames", [40, 9])
def test_prediction_and_animation(predictor, tmp_path, frames):
    video = np.random.default_rng(0).integers(0, 255, (3, frames, 112, 112), np.uint8)
    guesses = predictor.guesses(video)
    assert len(guesses) == 5 and np.isfinite(guesses).all()
    shown, heat = predictor.influence(video)
    assert len(shown) == len(heat) == min(8, -(-frames // 2)) and 0 <= heat.min() <= heat.max() <= 1
    save_animation(shown, heat, tmp_path / "out.gif")
    with Image.open(tmp_path / "out.gif") as gif:
        assert gif.n_frames == len(shown) and gif.size == (672, 336)


def test_usual_error_comes_from_validation(predictor):
    assert predictor.usual_error(50) == pytest.approx(4)


def test_report_compares_with_the_measured_ef(tmp_path):
    make_dataset(tmp_path, train=1, val=1, test=1, size=32)
    known = load_known(tmp_path)
    train, test = known.iloc[0], known.iloc[2]
    assert "Measured by experts" in describe([50] * 5, 6.0, 100, 63, test)
    assert "fair test" not in describe([50] * 5, 6.0, 100, 63, test)
    assert "fair test" in describe([50] * 5, 6.0, 100, 63, train)
    unknown = describe([38] * 5, None, 20, 63, None)
    assert "Measured" not in unknown and "Short video" in unknown and "**reduced**" in unknown
    assert load_known(tmp_path / "nowhere") is None
