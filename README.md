![Heart pumping strength from ultrasound video: 5.02 points average error on 1,277 new videos, about 12 hours to train](docs/figures/banner.svg)

Doctors measure how strongly a heart pumps with a number called the **ejection fraction (EF)**: the percentage of blood that leaves the left ventricle with each beat. This project trains a video network to estimate it straight from an ultrasound video.

- **Tested on new videos:** the average error is **5.02 EF points** on 1,277 videos the model had never seen. Always guessing the average EF gives 9.01.
- **It watches motion, not pictures:** the network reads 32 frames at a time and averages its guesses from five parts of the video.
- **Trained at home:** 15 epochs took about 12 hours on one 4 GB GTX 1650.

This is a research and portfolio project, not a medical device.

[What EF means](#what-ef-means) · [How it works](#how-it-works) · [Results](#results) · [Training](#training) · [Limits](#limits) · [Demo](#demo) · [Run it](#run-it)

## What EF means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/what-is-ef-dark.svg">
  <img src="docs/figures/what-is-ef-light.svg" width="100%" alt="A real ultrasound of a beating heart with the left ventricle marked. A healthy example empties from 100 to 40 ml, an EF of 60%. A weak one from 100 to 75 ml, an EF of 25%.">
</picture>

*The [heart ultrasound](https://commons.wikimedia.org/wiki/File:Ultrasound_of_human_heart_apical_4-cahmber_view.gif) in the figures and the demo picture is by Fruehaufsteher2, Wikimedia Commons, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). It is cropped and retimed, and the figures that contain it are shared under the same license. It is not from the dataset used here.*

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.svg">
  <img src="docs/figures/pipeline-light.svg" width="100%" alt="A heart video is cut into five clips of 32 frames. R(2+1)D-18 guesses the EF for each clip, and the five guesses are averaged into one.">
</picture>

The network is R(2+1)D-18. It first learned to recognize actions in everyday videos (Kinetics-400), and its last layer is replaced with a single output for EF. During training it sees a different random part of each video every epoch, shifted by up to 12 pixels, so it never sees exactly the same clip twice.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
  <img src="docs/figures/results-light.svg" width="100%" alt="Average error in EF points: always guessing the average 9.01, one clip per video 5.14, average of five clips 5.02.">
</picture>

| Average error in EF points | Test | 95% interval | RMSE | R² | Validation |
|---|---|---|---|---|---|
| Always guess the average | 9.01 | 8.55 to 9.47 | 12.23 | 0.00 | 9.18 |
| One clip per video | 5.14 | 4.89 to 5.39 | 6.95 | 0.68 | 5.16 |
| **Average of 5 clips** | **5.02** | **4.78 to 5.26** | **6.81** | **0.69** | **5.03** |

The model and the number of clips were chosen on 1,288 validation videos. The 1,277 test videos were then scored once, and the result barely changed. Averaging 15 clips instead of 5 gave 5.02 in validation, no real gain for three times the work.

**For comparison,** the [EchoNet-Dynamic paper](https://www.nature.com/articles/s41586-020-2145-8) reports 4.1 on the test videos. It averages over every heartbeat, and its published code trains for 45 epochs by default. This project averages five clips and trained for 15 epochs.

## Training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training-dark.svg">
  <img src="docs/figures/training-light.svg" width="100%" alt="Validation error falls from 6.43 in the first epoch to a best of 5.04 in epoch 12, and stays level after epoch 10.">
</picture>

**Fitting in 4 GB.** Only two clips fit comfortably on the graphics card at once. Gradients from ten such pairs are added up before each update, which gives the same update as a batch of 20. For that to hold, batch normalization keeps its pretrained statistics.

**What went wrong first.** With the paper's learning rate and that frozen normalization, the network got stuck guessing the average in small trials. Scaling the target and limiting the size of each update fixed it.

Each epoch took about 50 minutes. The numbers for every epoch are in [training_log.csv](results/training_log.csv).

## Demo

![The demo app: a heart ultrasound on the left, the same video with an orange heatmap over the left ventricle on the right, and a predicted EF of 57%](docs/figures/demo.png)

A small app shows the predicted EF for any heart video, and which parts of the picture influenced it most. It runs in your browser but stays on your own PC, so no video is uploaded anywhere. After the [setup](#run-it), with a trained model in `runs/ef/`:

```powershell
.venv\Scripts\python -m echo_ef.app
```

If you have the dataset, a button picks a random test video and compares the prediction with the experts' measurement. The heatmap is a clue to what the model uses, not proof.

## Limits

- **One training run.** The intervals cover which videos were held out, not the luck of a single run.
- **One hospital system.** All videos come from Stanford. The model hasn't been tried on videos from anywhere else.

## Run it

Needs Python 3.11 to 3.14 and, for training, an NVIDIA graphics card. In PowerShell on Windows:

```powershell
git clone https://github.com/fairuzfaiyaz/echo-ejection-fraction
cd echo-ejection-fraction
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m echo_ef.check_gpu
```

On Linux, use `.venv/bin/python` instead. The last command shows which settings fit your graphics card and how long an epoch will take.

**Get the data.** Request access on the [EchoNet-Dynamic page](https://echonet.github.io/dynamic/) and extract the zip to `data\EchoNet-Dynamic`, so that `FileList.csv` and `Videos` are directly inside it. To try the code without it, make a small fake dataset with `python -m echo_ef.synthetic --out synthetic_data`.

**Train and evaluate:**

```powershell
.venv\Scripts\python -m echo_ef.train --data "data\EchoNet-Dynamic" --out runs/ef --epochs 15 --lr-step 6
.venv\Scripts\python -m echo_ef.evaluate --data "data\EchoNet-Dynamic" --checkpoint runs/ef/best.pt
```

Training saves after every epoch. Add `--resume` to continue a stopped run, or `--grad-checkpoint` if memory runs out. Half precision (`--amp`) is off because some GTX 16-series cards [produce NaN with it](https://github.com/pytorch/pytorch/issues/58123).

**Skip the training:** download `best.pt` from [release v0.1](https://github.com/fairuzfaiyaz/echo-ejection-fraction/releases/tag/v0.1) into `runs/ef/` and run the second command.

| File | What it does |
|---|---|
| `echo_ef/data.py` | Reads the videos, cuts clips and checks the dataset |
| `echo_ef/model.py` | The network |
| `echo_ef/train.py`, `echo_ef/engine.py` | Training, prediction and metrics |
| `echo_ef/evaluate.py` | Scores a trained model |
| `echo_ef/app.py` | The demo app |
| `echo_ef/check_gpu.py` | Finds settings that fit your graphics card |
| `echo_ef/synthetic.py` | Makes fake heart videos for trying the code |
| `scripts/make_figures.py` | Draws the animated figures on this page |
| `tests/` | 29 tests that need no dataset or graphics card (`python -m pytest`) |

## Data credit and terms

The videos come from Stanford's [EchoNet-Dynamic](https://echonet.github.io/dynamic/) dataset: 10,030 heart ultrasounds, each from a different patient. The dataset isn't included here. Its terms allow personal, non-commercial research and forbid sharing the data. The trained model is for non-commercial research only as well.

> Ouyang D, He B, Ghorbani A, et al. Video-based AI for beat-to-beat assessment of cardiac function. *Nature* 2020; 580:252-256.

## License

The code is under the [MIT license](LICENSE). It does not cover:

- **The trained model** (`best.pt`): non-commercial research only, because of the dataset's terms.
- **The heart ultrasound and the figures that contain it** (`real-scan.gif`, `banner.svg`, `what-is-ef-*.svg`, `pipeline-*.svg` and `demo.png` in `docs/figures/`): [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), scan by Fruehaufsteher2.
- **The dataset:** not included here. Stanford's terms apply.
