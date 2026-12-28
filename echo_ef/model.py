"""R(2+1)D-18 with a single ejection fraction output."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


def load_checkpoint(path, device):
    """Read a trained model. Returns it with the rest of the checkpoint (mean, std, config)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = EFModel(pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


class EFModel(nn.Module):
    """Video network pretrained on Kinetics-400 with its classifier replaced by one output.

    Batch norm always uses its stored statistics. A 4 GB card only fits a few clips at a
    time, which is too few to estimate them. It also makes gradient accumulation over
    small batches equal to one large batch.

    The last layer predicts how many standard deviations a video is from the average training
    EF. `forward` converts that to percent.
    """

    def __init__(self, pretrained=True, ef_mean=0.0, ef_std=1.0, grad_checkpoint=False):
        super().__init__()
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        self.net = r2plus1d_18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        nn.init.zeros_(self.net.fc.bias)
        self.register_buffer("ef_mean", torch.tensor(float(ef_mean)))
        self.register_buffer("ef_std", torch.tensor(float(ef_std)))
        self.grad_checkpoint = grad_checkpoint

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm3d):
                module.eval()
        return self

    def forward(self, x):
        net = self.net
        for stage in (net.stem, net.layer1, net.layer2, net.layer3, net.layer4):
            if self.grad_checkpoint and torch.is_grad_enabled():
                # Recompute this stage in the backward pass instead of storing it.
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
        scaled = net.fc(net.avgpool(x).flatten(1)).squeeze(1)
        return self.ef_mean + self.ef_std * scaled
