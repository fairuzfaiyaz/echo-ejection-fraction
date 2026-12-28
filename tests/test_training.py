import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from echo_ef import evaluate, train
from echo_ef.engine import predict, regression_metrics, train_epoch
from echo_ef.model import EFModel
from echo_ef.synthetic import make_dataset


def fresh_model(**options):
    torch.manual_seed(0)
    return EFModel(pretrained=False, ef_mean=50.0, ef_std=10.0, **options)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    make_dataset(folder, train=8, val=3, test=3, size=32)
    return folder


def options(dataset, out, *extra):
    return [
        "--data", str(dataset), "--out", str(out), "--no-pretrained", "--device", "cpu", "--workers", "0",
        "--length", "8", "--shift", "4", "--batch-size", "4", "--micro-batch", "2", *extra,
    ]


def test_model_gives_one_number_per_clip_near_the_starting_ef():
    out = fresh_model()(torch.randn(2, 3, 8, 32, 32))
    assert out.shape == (2,)
    assert (out - 50).abs().max() < 20


def test_batch_norm_statistics_stay_fixed_while_weights_train():
    model = fresh_model().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model(torch.randn(2, 3, 8, 32, 32)).sum().backward()
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items() if "running" in k)
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("micro_batch, grad_checkpoint", [(1, False), (2, False), (2, True)])
def test_memory_savers_do_not_change_the_training_step(micro_batch, grad_checkpoint):
    torch.manual_seed(1)
    data = TensorDataset(torch.randn(4, 3, 8, 32, 32), torch.tensor([30.0, 45.0, 60.0, 70.0]))

    def step(size, checkpointing):
        model = fresh_model(grad_checkpoint=checkpointing)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        loss = train_epoch(model, DataLoader(data, size), optimizer, scaler, torch.device("cpu"), 4 // size)
        return loss, model

    loss, model = step(micro_batch, grad_checkpoint)
    full_loss, full_model = step(4, False)
    assert loss == pytest.approx(full_loss, rel=1e-4)
    for a, b in zip(model.parameters(), full_model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_gradient_is_clipped():
    data = TensorDataset(torch.randn(2, 3, 8, 32, 32), torch.tensor([0.0, 100.0]))
    model = fresh_model()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    train_epoch(model, DataLoader(data, 2), optimizer, scaler, torch.device("cpu"), 1, clip_norm=0.01)
    moved = torch.stack([(a - b).norm() for a, b in zip(before, model.parameters(), strict=True)]).norm()
    assert moved.item() == pytest.approx(0.01, rel=0.01)


def test_nan_loss_stops_training():
    data = TensorDataset(torch.full((2, 3, 8, 32, 32), float("nan")), torch.zeros(2))
    model = fresh_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    with pytest.raises(RuntimeError, match="loss became nan"):
        train_epoch(model, DataLoader(data, 2), optimizer, torch.amp.GradScaler("cpu", enabled=False),
                    torch.device("cpu"), 1)


def test_predict_keeps_clips_with_their_video():
    class FirstPixel(torch.nn.Module):
        def forward(self, x):
            return x[:, 0, 0, 0, 0]

    clips = torch.arange(6.0).view(3, 2, 1, 1, 1, 1).expand(3, 2, 3, 2, 4, 4)
    loader = DataLoader(TensorDataset(clips, torch.tensor([1.0, 2.0, 3.0])), 1)
    predictions, truth = predict(FirstPixel(), loader, torch.device("cpu"), clip_batch=4)
    assert predictions.tolist() == [[0, 1], [2, 3], [4, 5]] and truth.tolist() == [1, 2, 3]


def test_metrics():
    m = regression_metrics([50, 60, 70], [52, 60, 66])
    assert m["mae"] == pytest.approx(2) and m["rmse"] == pytest.approx((20 / 3) ** 0.5)
    assert m["r2"] == pytest.approx(0.9)
    assert m["mae_95ci"][0] <= 2 <= m["mae_95ci"][1]


def test_resumed_run_matches_uninterrupted_run_and_can_be_evaluated(dataset, tmp_path):
    train.main(options(dataset, tmp_path / "full", "--epochs", "2"))
    train.main(options(dataset, tmp_path / "split", "--epochs", "1"))
    with pytest.raises(SystemExit, match="already holds a run"):
        train.main(options(dataset, tmp_path / "split", "--epochs", "2"))
    with pytest.raises(SystemExit, match="lr"):
        train.main(options(dataset, tmp_path / "split", "--epochs", "2", "--resume", "--lr", "0.1"))
    train.main(options(dataset, tmp_path / "split", "--epochs", "2", "--resume"))

    full, split = (torch.load(tmp_path / run / "last.pt", weights_only=True) for run in ("full", "split"))
    assert full["epoch"] == split["epoch"] == 2
    for name, value in full["model"].items():
        torch.testing.assert_close(value, split["model"][name])
    assert len((tmp_path / "split" / "log.csv").read_text().splitlines()) == 3

    checkpoint = tmp_path / "full" / "best.pt"
    results = evaluate.main(["--data", str(dataset), "--checkpoint", str(checkpoint), "--device", "cpu",
                             "--workers", "0"])
    assert results["split"] == "val" and results["videos"] == 3
    assert json.loads((tmp_path / "full" / "val_metrics.json").read_text()) == results
    assert not (tmp_path / "full" / "test_metrics.json").exists()
    assert np.isfinite(results["average_of_5_clips"]["mae"])
