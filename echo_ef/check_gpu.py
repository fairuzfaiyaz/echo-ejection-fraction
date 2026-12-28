"""Find training settings that fit this GPU and estimate the time per epoch. Needs no data.

    python -m echo_ef.check_gpu
"""

import argparse
import time

import torch
from torch.nn.functional import mse_loss

from echo_ef.model import EFModel

TRAIN_VIDEOS = 7465  # size of the EchoNet-Dynamic TRAIN split


def measure(micro_batch, grad_checkpoint, amp, steps=5):
    """Peak memory in GB, seconds per clip and whether outputs were finite. None if out of memory."""
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = EFModel(pretrained=False, grad_checkpoint=grad_checkpoint).cuda().train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
        clips = torch.randn(micro_batch, 3, 32, 112, 112, device="cuda")
        target = torch.zeros(micro_batch, device="cuda")
        finite = True
        for step in range(steps + 1):
            if step == 1:  # the first step includes one-off setup
                torch.cuda.synchronize()
                started = time.time()
            with torch.autocast("cuda", torch.float16, enabled=amp):
                predicted = model(clips)
            finite &= bool(torch.isfinite(predicted).all())
            mse_loss(predicted.float(), target).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = (time.time() - started) / steps / micro_batch
        return torch.cuda.max_memory_reserved() / 2**30, seconds, finite
    except torch.cuda.OutOfMemoryError:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amp", action="store_true", help="also test fp16")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit(
            "PyTorch cannot see a GPU. On Windows, plain `pip install torch` gives a CPU-only build. "
            "Install the CUDA build as described in the README."
        )
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_properties(0)
    total = gpu.total_memory / 2**30
    print(f"{gpu.name}, {total:.1f} GB, PyTorch {torch.__version__}")
    for amp in [False, True] if args.amp else [False]:
        for micro_batch in (1, 2, 4):
            for grad_checkpoint in (False, True):
                flags = f"--micro-batch {micro_batch}{' --grad-checkpoint' if grad_checkpoint else ''}{' --amp' if amp else ''}"
                result = measure(micro_batch, grad_checkpoint, amp)
                if result is None:
                    print(f"  {flags:42} does not fit")
                    continue
                memory, seconds, finite = result
                # Windows can spill into much slower system memory instead of failing.
                note = "" if memory < 0.9 * total else "  (too close to the limit)"
                note += "" if finite else "  (gives NaN, do not use)"
                print(
                    f"  {flags:42} {memory:4.1f} GB  {seconds:5.2f} s/clip  "
                    f"about {seconds * TRAIN_VIDEOS / 60:3.0f} min of training per epoch{note}"
                )
    print("Pick the fastest line that fits. Loading videos and validation add some time to each epoch.")


if __name__ == "__main__":
    main()
