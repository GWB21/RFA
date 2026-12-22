# Training from scratch

These steps rebuild the training set from the official SA-1B archives, train the final model of the paper, and
evaluate it on the 67 test sets. We followed this guide once from an empty environment on one NVIDIA RTX 6000 Ada
(48 GB), 8 CPU cores and network storage (NFS). The times, sizes and results below are from that run.

| Step | Needs | Time | Disk |
|---|---|---|---|
| 1. Environment | Python 3.11, internet | a few minutes | about 6 GB |
| 2. Training images | SA-1B license, 16 archives, GPU with 16 GB for the round trips | crops about 35 min, round trips about 3 h 15 min | 188 GB of archives (can be deleted after the crop step) + 69 GB |
| 3. Training | GPU with 8 GB (5.5 GB used) | 3 h 20 min | 0.4 GB |
| 4. Evaluation | test sets of [DATA.md](DATA.md), section 2 | 11 min | 31 GB of test images |

## 1. Environment

```bash
git clone https://github.com/GWB21/RFA.git && cd RFA
python3.11 -m venv .venv && source .venv/bin/activate
# with uv instead: uv venv --python 3.11 .venv && source .venv/bin/activate, and write "uv pip install" below

# PyTorch first, built for your CUDA driver (check the "CUDA Version" printed by nvidia-smi):
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130   # driver with CUDA 13.0 or newer
# pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124  # driver with CUDA 12.4 to 12.9

pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # must print True
```

We tested both PyTorch builds above with the other versions pinned in `requirements.txt`.

## 2. Training images (SA-1B)

The training set is 53,725 SA-1B photographs (53,525 for training, 200 held out for logging) from the 16 archives
listed in `lists/sa1b_shards.txt`. Each photograph is center-cropped to 512 x 512 at its native resolution and then
passed once (`sd21_x1`) and twice (`sd21_x2`) through the Stable Diffusion 2.1 autoencoder
([`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse), 32-bit).

1. Accept the SA-1B license on the [official page](https://ai.meta.com/datasets/segment-anything-downloads/) and
   download the file with the archive links.
2. Download the 16 archives named in `lists/sa1b_shards.txt` (about 11.8 GB each, 188 GB in total) into one folder.
3. Build the set:

```bash
python scripts/build_train_set.py --sa1b_dir /data/sa1b --out /data/rfa_train
```

The script first writes the crops (`real/`, CPU only, spread over `--workers` processes; by default the CPUs of the
Slurm job or of the machine) and then the two round trips (`sd21_x1/`, `sd21_x2/`, GPU).
Finished files are skipped, so the script can be stopped and restarted. With little disk space, process one archive
at a time and delete it afterwards:

```bash
python scripts/build_train_set.py --sa1b_dir /data/sa1b --out /data/rfa_train --steps crop --shards sa_000000
# ... repeat for the other 15 archives, then
python scripts/build_train_set.py --out /data/rfa_train --steps recon
```

4. Check the crops against ours (the decoded pixels of all 53,725 crops must match):

```bash
python scripts/check_train_set.py --data_root /data/rfa_train
```

The script also counts how many round-trip images match ours exactly. Most of them differ slightly on another GPU or
PyTorch build. In our run, all 53,725 crops matched, and 18% of the round-trip images were identical. In a sample of
2,000 images, 0.9% (`sd21_x1`) and 4.2% (`sd21_x2`) of the pixel values differed, nearly all by one gray level. The mean
difference was 0.01 and 0.04 gray levels, while a reconstruction differs from its photograph by 8 to 9. The results in
section 4 come from these images.

## 3. Training

```bash
python train.py --data_root /data/rfa_train --train_ids lists/train_ids.txt --val_ids lists/val_ids.txt --out runs/rfa
```

Keep the training images on a local disk if possible. On network storage, raise `--workers` (default 8) until
`nvidia-smi` shows the GPU busy: in our run on NFS, 24 workers cut an epoch from about 24 to 12 minutes on the same
8 CPU cores. The weights are saved only after the last epoch, so allow enough time for the full run.

`train.py` contains only the final recipe of the paper: DINOv2-B/14 with registers, patch embedding resampled to 7,
CLS token, full fine-tuning, AdamW (weight decay 1e-4; head 1e-4, backbone 3e-5 with layer-wise decay 0.75), cosine
schedule, batch 16, 16 epochs of 60,000 samples, bf16 autocast, class-weighted BCE (real weight 2), and the weights of
the last epoch. The augmentations follow Appendix B of the paper: residual rescaling of the reconstructions (p = 0.5,
factors {-0.5, -0.25, 0.25, 0.5, 0.71, 1.25, 1.8}), sharpening of real images, downscaling, crop and upscaling, and
JPEG. Each epoch prints the training loss and the balanced accuracy on the 200 held-out photographs and their
reconstructions. The result is `runs/rfa/model.safetensors` and `runs/rfa/config.json`, the same format as the
released weights.

## 4. Evaluation

Arrange the test images as described in [DATA.md](DATA.md), section 2, then:

```bash
python evaluate.py --weights runs/rfa --manifest lists/test_manifest.csv --data_root DATA_ROOT --save runs/rfa/scores.npz
```

`--workers` sets the number of threads that read images (default 8); raise it as well on network storage.

Training is not bit-identical from run to run (random augmentation, data-loader order, GPU kernels), so compare
with the spread of our three training seeds rather than with one number:

| | Recent 11 generators: bAcc | AUROC | TPR@1%FPR | All 67 sets: bAcc | AUROC |
|---|---|---|---|---|---|
| Paper, three seeds (`scores/rfa_final*.npz`) | .943 to .956 | .979 to .983 | .886 to .910 | .894 to .906 | .955 to .962 |
| This guide followed once (RTX 6000 Ada) | .951 | .983 | .894 | .900 | .958 |
