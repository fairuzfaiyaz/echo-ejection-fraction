# Heart pumping strength from ultrasound video

A 3D video CNN watches an echocardiogram of a beating heart and estimates its **ejection fraction (EF)**: the share of blood the left ventricle pumps out with each beat, as a percentage.

![Two simulated beating hearts, one with an EF of 60% and one with an EF of 25%](docs/hearts.gif)

*Simulated animation. The dataset's terms do not allow sharing patient scans.*

| | |
|---|---|
| Task | Regression from video to one number |
| Data | [EchoNet-Dynamic](https://echonet.github.io/dynamic/), 10,030 echocardiogram videos from Stanford |
| Model | R(2+1)D-18 pretrained on Kinetics-400, with one output |
| Metric | Mean absolute error (MAE) in EF percentage points |
| Hardware target | One 4 GB GPU (GTX 1650) |

## Results so far

Validation split, 1,288 videos:

| | MAE (EF points) | 95% interval | RMSE | R² |
|---|---|---|---|---|
| Always predicting the average training EF | 9.18 | 8.76 to 9.65 | 12.31 | 0.00 |
| This model, one clip per video | 5.16 | 4.89 to 5.41 | 6.94 | 0.68 |
| This model, average of 5 clips per video | **5.03** | 4.77 to 5.27 | 6.75 | 0.70 |

![Validation error by epoch: it falls from 6.43 to a best of 5.04, against 9.18 for always guessing the average](docs/training.svg)

The model is the best of 15 epochs, chosen on the same validation videos, so its score may be slightly optimistic. The test split has not been used yet. Training took about 12 hours on a GTX 1650 with 4 GB. The numbers behind the chart are in [training_log.csv](results/training_log.csv).

This is a learning project, not a medical device.

## Setup

Needs Python 3.11 or newer.

```bash
git clone https://github.com/fairuzfaiyaz/echo-ejection-fraction
cd echo-ejection-fraction
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux
```

On **Windows**, install the CUDA build of PyTorch first, because the default one cannot use the GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

If that address stops working, take the current command from [pytorch.org](https://pytorch.org/get-started/locally/). Then, on either system:

```bash
pip install -r requirements.txt
python -m echo_ef.check_gpu
```

`check_gpu` needs no data. It tries several batch sizes and reports which ones fit on the GPU and roughly how long an epoch will take.

## Data

Request access from the [EchoNet-Dynamic page](https://echonet.github.io/dynamic/) and extract the zip. `--data` is the folder that contains `FileList.csv` and `Videos/`.

The terms of use allow personal, non-commercial research and forbid sharing any part of the data. The `.gitignore` keeps videos, CSV files, model weights and predictions out of this repository.

To try the code without the real data, make a small fake dataset of beating ellipses:

```bash
python -m echo_ef.synthetic --out synthetic_data
python -m echo_ef.train --data synthetic_data --out runs/trial --epochs 1
```

## Train

Start with a short trial on 200 videos per split, then run the full training:

```bash
python -m echo_ef.train --data path/to/EchoNet-Dynamic --out runs/trial --limit 200 --epochs 2
python -m echo_ef.train --data path/to/EchoNet-Dynamic --out runs/ef --epochs 15 --lr-step 6
```

The second command gave the results above, at about 50 minutes per epoch on a GTX 1650. A checkpoint is saved after every epoch, so you can stop at any time and continue later with the same command plus `--resume`. If the GPU runs out of memory, add `--grad-checkpoint`, or use `--micro-batch 1`.

## Evaluate

```bash
python -m echo_ef.evaluate --data path/to/EchoNet-Dynamic --checkpoint runs/ef/best.pt
```

This prints the MAE, RMSE and R² on the validation split for three predictors: the average of 5 clips per video, a single clip, and a baseline that always answers with the average training EF. Add `--split test` once, after all choices are final.

For reference, the [EchoNet-Dynamic paper](https://www.nature.com/articles/s41586-020-2145-8) reports a test MAE of 4.1, averaging over every heartbeat in the video.

## Trained model

The model behind the results above is in [release v0.1](https://github.com/fairuzfaiyaz/echo-ejection-fraction/releases/tag/v0.1). Download `best.pt` into `runs/ef/` to evaluate it without training. It is for non-commercial research only, like the dataset it was trained on.

## How it works

![Video, clips, R(2+1)D-18, average over clips, ejection fraction](docs/pipeline.svg)

1. **Clips.** Training sees 32 frames, every second one, from a new random start each epoch. Short videos are padded with black frames.
2. **Normalization.** Each color channel is standardized with the mean and standard deviation of 128 training videos.
3. **Augmentation.** Each clip is shifted by up to 12 pixels, as in the paper's code.
4. **Loss.** Mean squared error on EF. The output starts at the average training EF, and gradients are clipped, because without clipping the network got stuck at predicting the average.
5. **Model selection.** The epoch with the lowest validation MAE is kept. Test videos are never read during training.

**Fitting in 4 GB.** Two clips go through the GPU at a time, and gradients are added up over 10 such batches before each update, which gives the same update as a batch of 20. For that to hold, batch normalization keeps its pretrained statistics instead of estimating them from two clips. This, the clipping and the higher learning rate differ from the paper's training. Half precision (`--amp`) is off by default because some GTX 16-series cards [produce NaN with it](https://github.com/pytorch/pytorch/issues/58123).

## Figures

`python scripts/make_figures.py` redraws the figures on this page.

## Tests

```bash
python -m pytest
```

The tests use generated videos, so they need neither the dataset nor a GPU.
