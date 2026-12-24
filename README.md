# Residual Family Augmentation (RFA)

Code and models for **"Residual Family Augmentation for Detecting Images from High-Fidelity Autoencoders"** (ICLR 2027).

The detector is a DINOv2-B/14 (with registers) whose patch embedding is resampled to stride 7, trained on SA-1B
photographs and their Stable Diffusion 2.1 autoencoder reconstructions. During training the residual between a
photograph and its reconstruction is rescaled by a random factor (residual family augmentation), so the detector
learns the whole family of autoencoder residuals instead of the one autoencoder it was trained on.

| | |
|---|---|
| Project page | https://gwb21.github.io/RFA |
| Paper | https://arxiv.org/abs/2612.38249 |
| Weights | Hugging Face, coming soon (final model and two more training seeds) |
| Data | [DATA.md](DATA.md); generated images on Hugging Face, coming soon |

## Overview

<p align="center"><img src="docs/static/overview.jpg" width="100%" alt="Training of the detector: residual scaling, second reconstruction pass, and a DINOv2 ViT-B backbone with its patch embedding resampled to 7 pixels"></p>

**Training.** Each photograph passes once or twice through the fixed SD 2.1 autoencoder. The residual is added back to
the photograph at several magnitudes and both signs, and every such image is labeled fake.

<p align="center"><img src="docs/static/sweep.jpg" width="100%" alt="Residual Scaling Sweep: one residual added back to a photograph at scales from -1 to 2.8, and the balanced accuracy of seven public detectors along the sweep"></p>

**Residual Scaling Sweep.** (a) One residual added back to a photograph at scale β. (b) Balanced accuracy of seven
public detectors along the sweep, with older 4-channel decoders in blue and newer decoders in red.

## Release status

- [x] Inference, evaluation and training code (final recipe of the paper)
- [x] Test manifest (67 sets), file hashes, training identifiers (`lists/`)
- [x] Per-image scores of the three released models on all 67 test sets (`scores/`)
- [ ] Model weights on Hugging Face (coming soon)
- [ ] Images that we generated (newT2I and closed generators) on Hugging Face (coming soon)

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130    # driver with CUDA 13.0 or newer
# pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # driver with CUDA 12.4 to 12.9
pip install -r requirements.txt
```

We tested Python 3.11 with both PyTorch builds and the versions pinned in `requirements.txt`.

## Detect

`WEIGHTS` below is a folder with `model.safetensors` and `config.json`, for example `runs/rfa` after
[training](TRAIN.md), or the Hugging Face id once the weights are released.

```bash
python infer.py --weights WEIGHTS --input photo.jpg
python infer.py --weights WEIGHTS --input folder/ --out scores.csv
```

The score is the probability that an image is generated; the paper calls an image generated when the score is at
least 0.5. Each image is center-cropped to 224 x 224 (images with a shorter side below 224 are first enlarged with
bicubic resampling), so the detector looks at the central region of large images.

```python
from PIL import Image
import torch
from rfa.model import load_detector
from rfa.transforms import eval_preprocess

model, cfg = load_detector("WEIGHTS", "cuda")
x = eval_preprocess(Image.open("photo.jpg"), cfg["eval_crop"]).unsqueeze(0).cuda()
with torch.no_grad():
    p_generated = torch.sigmoid(model(x)).item()
```

## Evaluate

The test protocol has 67 sets from 8 benchmarks, each with 500 real and 500 generated images
(`lists/test_manifest.csv`). [DATA.md](DATA.md) lists what to download and how to arrange it.

```bash
# from the released per-image scores (no images needed): prints the numbers of the paper
python evaluate.py --scores scores/rfa_final.npz --manifest lists/test_manifest.csv
# from the images
python evaluate.py --weights WEIGHTS --manifest lists/test_manifest.csv --data_root DATA_ROOT --save my_scores.npz
```

The script reports bAcc at threshold 0.5, AUROC and the false-positive rate on real images for every set, the mean
over the 11 recent generators, the other 56 sets by benchmark, and all 67 sets.

The scores in the paper were computed on GPUs where PyTorch, with its default settings, runs the patch-embedding
convolution in TF32. The released configuration rounds the inputs and weights of that one convolution to TF32
explicitly (`"tf32_patch_embedding": true` in `config.json`), so the same scores come out on other GPUs and on the
CPU: on 1,608 test images the largest difference from the released scores is 2e-5. Keep TF32 matrix multiplication
off (`torch.backends.cuda.matmul.allow_tf32 = False`, the PyTorch default); turning it on moves some scores by up to
0.005.

## Train

[TRAIN.md](TRAIN.md) goes from the SA-1B archives to the numbers of the paper: build the training set, train, check
the crops against ours, and compare the result with our three training seeds. In short:

```bash
python scripts/build_train_set.py --sa1b_dir /data/sa1b --out /data/rfa_train
python train.py --data_root /data/rfa_train --train_ids lists/train_ids.txt --val_ids lists/val_ids.txt --out runs/rfa
python evaluate.py --weights runs/rfa --manifest lists/test_manifest.csv --data_root DATA_ROOT
```

## Repository

```
rfa/model.py          detector, saving and loading (local folder or Hugging Face id)
rfa/transforms.py     evaluation preprocessing and training augmentation
rfa/data.py           training dataset
infer.py  evaluate.py  train.py
scripts/              rebuild the training set and the test sets that we cannot redistribute, check a local copy
lists/                training ids and pixel hashes, test manifest, file hashes
TRAIN.md  DATA.md     training from scratch, data sources
scores/               per-image scores of the released models (keys <bench>/<set>/real|fake, manifest order)
docs/                 project page
```

## License

Code: MIT ([LICENSE](LICENSE)), except `scripts/rrdbnet.py`, which is copied from
[BasicSR](https://github.com/XPixelGroup/BasicSR) under the Apache License 2.0. Weights: CC BY-NC 4.0. The training data
(SA-1B) and the benchmarks keep their own licenses, see [DATA.md](DATA.md).

## Citation

```bibtex
@inproceedings{bae2027rfa,
  title     = {Residual Family Augmentation for Detecting Images from High-Fidelity Autoencoders},
  author    = {Bae, GeunWoo and Yoo, YoungJoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
