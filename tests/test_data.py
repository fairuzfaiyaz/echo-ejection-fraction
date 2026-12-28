import numpy as np
import pandas as pd
import pytest
import torch

from echo_ef.data import (
    RandomClips,
    SpreadClips,
    channel_stats,
    load_file_list,
    load_video,
    normalize,
    random_shift,
    sample_clip,
    spread_starts,
)
from echo_ef.synthetic import make_dataset, write_video


@pytest.fixture
def dataset(tmp_path):
    make_dataset(tmp_path, train=4, val=2, test=2, size=32)
    return tmp_path


def edit_csv(folder, change):
    files = pd.read_csv(folder / "FileList.csv")
    change(files)
    files.to_csv(folder / "FileList.csv", index=False)


def counting_video(frames):
    """A video whose pixels hold the frame number (counting from 1)."""
    return np.broadcast_to(np.arange(1, frames + 1, dtype=np.uint8)[None, :, None, None], (3, frames, 4, 4))


def test_load_video_shape_order_and_colors(tmp_path):
    frames = np.zeros((7, 24, 32, 3), np.uint8)
    frames[..., 0] = 200  # blue, in OpenCV's channel order
    frames[4:] = 0
    write_video(tmp_path / "v.avi", frames)
    video = load_video(tmp_path / "v.avi")
    assert video.shape == (3, 7, 24, 32) and video.dtype == np.uint8
    assert video[2, 0].mean() > 180 and video[0, 0].mean() < 20  # RGB: blue is last
    assert video[2, 5].mean() < 20


def test_unreadable_video_is_an_error(tmp_path):
    (tmp_path / "bad.avi").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="bad.avi"):
        load_video(tmp_path / "bad.avi")


def test_sample_clip_takes_every_second_frame():
    clip = sample_clip(counting_video(100), start=10)
    assert clip.shape == (3, 32, 4, 4)
    assert clip[0, :, 0, 0].tolist() == list(range(11, 75, 2))


def test_sample_clip_pads_short_videos_with_black():
    clip = sample_clip(counting_video(10), start=0, length=8)
    assert clip[0, :, 0, 0].tolist() == [1, 3, 5, 7, 9, 0, 0, 0]


def test_spread_starts_cover_the_video_without_padding():
    starts = spread_starts(200, 5)
    assert starts[0] == 0 and starts[-1] + 63 == 200
    assert spread_starts(200, 1).tolist() == [68]
    assert spread_starts(30, 3).tolist() == [0, 0, 0]


def test_channel_stats_standardize_the_videos(dataset):
    files = load_file_list(dataset)
    mean, std = channel_stats(files["path"])
    pixels = np.concatenate([normalize(load_video(p), mean, std).reshape(3, -1) for p in files["path"]], 1)
    np.testing.assert_allclose(pixels.mean(1), 0, atol=1e-3)
    np.testing.assert_allclose(pixels.std(1), 1, atol=1e-3)


def test_random_shift_moves_all_frames_together():
    torch.manual_seed(0)
    clip = np.random.default_rng(0).random((3, 5, 16, 16), np.float32)
    clip[:] = clip[:, :1]
    shifted = random_shift(clip, 4)
    assert shifted.shape == clip.shape
    assert (shifted == shifted[:, :1]).all() and not (shifted == clip).all()


def test_random_clips_change_between_accesses_but_follow_the_seed(dataset):
    data = RandomClips(load_file_list(dataset), [0] * 3, [1] * 3, length=8, shift=4)
    torch.manual_seed(1)
    first, second = data[0][0], data[0][0]
    torch.manual_seed(1)
    assert torch.equal(first, data[0][0]) and not torch.equal(first, second)


def test_spread_clips_shape(dataset):
    files = load_file_list(dataset)
    clips, ef = SpreadClips(files, [0] * 3, [1] * 3, n_clips=5)[1]
    assert clips.shape == (5, 3, 32, 32, 32) and ef == pytest.approx(files["EF"].iloc[1])


def test_file_list_accepts_names_with_and_without_suffix(dataset):
    edit_csv(dataset, lambda f: f.__setitem__("FileName", f["FileName"] + ".avi"))
    assert load_file_list(dataset)["Split"].value_counts().to_dict() == {"TRAIN": 4, "VAL": 2, "TEST": 2}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda f: f.__setitem__("EF", f["EF"] / 100), "fraction"),
        (lambda f: f.__setitem__("Split", "HOLDOUT"), "Split"),
        (lambda f: f.__setitem__("FileName", "SAME"), "Repeated"),
    ],
)
def test_file_list_rejects_bad_tables(dataset, change, message):
    edit_csv(dataset, change)
    with pytest.raises(ValueError, match=message):
        load_file_list(dataset)


def test_file_list_reports_missing_videos(dataset):
    (dataset / "Videos" / "FAKE00003.avi").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 8 videos.*FAKE00003"):
        load_file_list(dataset)
