"""Rebuild the training set from the official SA-1B archives (the images themselves cannot be redistributed).

1. Download the 16 SA-1B archives listed in lists/sa1b_shards.txt from the official SA-1B page
   (https://ai.meta.com/datasets/segment-anything-downloads/, accept the SA-1B license first) into --sa1b_dir.
2. python scripts/build_train_set.py --sa1b_dir /data/sa1b --out data/rfa_train
   Step "crop":  every id of lists/train_ids.txt and lists/val_ids.txt -> 512x512 center crop at native resolution
                 (no resampling) -> <out>/real/<id>.png
   Step "recon": SD 2.1 autoencoder (stabilityai/sd-vae-ft-mse), 32-bit, one round trip -> <out>/sd21_x1/<id>.png,
                 and a second round trip of that PNG -> <out>/sd21_x2/<id>.png  (needs a GPU)
Existing outputs are skipped, so the script can be stopped and restarted.
"""
import argparse
import io
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, "..", "lists")

ap = argparse.ArgumentParser()
ap.add_argument("--sa1b_dir", default="", help="folder with sa_000000.tar, ... (needed for the crop step)")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", default="crop,recon")
ap.add_argument("--shards", default="", help="comma-separated archive names to crop now (default: all 16)")
ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or len(os.sched_getaffinity(0)),
                help="processes for the crop step (default: the CPUs of the Slurm job, else all CPUs available)")
ap.add_argument("--readers", type=int, default=8, help="archives read at the same time")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
read = lambda p: [l.strip() for l in open(p) if l.strip()]
IDS = read(os.path.join(LISTS, "train_ids.txt")) + read(os.path.join(LISTS, "val_ids.txt"))
SHARDS = read(os.path.join(LISTS, "sa1b_shards.txt"))
C = a.crop


def crop_one(job):
    """Decode one SA-1B photograph, cut the 512 x 512 center at native resolution, save it as PNG."""
    data, dst = job
    im = Image.open(io.BytesIO(data)).convert("RGB"); W, H = im.size
    if min(W, H) < C:
        return 0
    l, t = (W - C) // 2, (H - C) // 2
    im.crop((l, t, l + C, t + C)).save(dst, compress_level=1)
    return 1


def read_shard(shard, pool, slots, counts, lock, errors):
    """Stream one archive (archives cannot be split) and hand the wanted photographs to the worker processes."""
    want = {f"{u}.jpg" for u in IDS}
    out = os.path.join(a.out, "real")

    def done(r):
        with lock:
            counts[shard] += r
        slots.release()

    def failed(e):
        errors.append(e); slots.release()

    with tarfile.open(os.path.join(a.sa1b_dir, f"{shard}.tar"), "r|*") as tf:
        for m in tf:
            fn = os.path.basename(m.name)
            if not m.isfile() or fn not in want:
                continue
            dst = os.path.join(out, fn[:-4] + ".png")
            if os.path.exists(dst):
                with lock:
                    counts[shard] += 1
                continue
            data = tf.extractfile(m).read()
            slots.acquire()   # bounds the number of photographs held in memory
            pool.apply_async(crop_one, ((data, dst),), callback=done, error_callback=failed)
    print(f"  {shard}: read", flush=True)


if "crop" in a.steps:
    import threading
    os.makedirs(os.path.join(a.out, "real"), exist_ok=True)
    todo = [s.strip() for s in a.shards.split(",") if s.strip()] or SHARDS
    unknown = sorted(set(todo) - set(SHARDS))
    if unknown:
        raise SystemExit(f"not in lists/sa1b_shards.txt: {unknown}")
    # one reader thread per archive (up to --readers), --workers processes decode, crop and save
    counts, lock, errors = {s: 0 for s in todo}, threading.Lock(), []
    slots = threading.BoundedSemaphore(8 * a.workers)
    with Pool(a.workers) as pool, ThreadPoolExecutor(min(a.readers, len(todo))) as readers:
        list(readers.map(lambda s: read_shard(s, pool, slots, counts, lock, errors), todo))
        pool.close(); pool.join()
    if errors:
        raise SystemExit(f"{len(errors)} photographs failed, first error: {errors[0]!r}")
    for s in todo:
        print(f"  {s}: {counts[s]} crops", flush=True)
    have = sum(os.path.exists(os.path.join(a.out, "real", f"{u}.png")) for u in IDS)
    print(f"crop: {have} / {len(IDS)} images", flush=True)
    if have != len(IDS):
        if not a.shards:
            raise SystemExit("some ids were not found: check that all 16 archives are complete")
        if "recon" in a.steps:
            raise SystemExit("crop the remaining archives before the recon step")

if "recon" in a.steps:
    import torch
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32).to(a.device).eval()
    # threads read the next batch and write the previous one while the GPU works
    io_pool = ThreadPoolExecutor(8)
    load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32)

    def save(im, p):  # write then rename, so a stopped run never leaves a cut file behind
        Image.fromarray(im).save(p + ".tmp", format="PNG", compress_level=1)
        os.replace(p + ".tmp", p)

    for k, (ind, od) in enumerate((("real", "sd21_x1"), ("sd21_x1", "sd21_x2")), 1):
        os.makedirs(os.path.join(a.out, od), exist_ok=True)
        todo = [u for u in IDS if not os.path.exists(os.path.join(a.out, od, f"{u}.png"))]
        print(f"round trip {k}: {len(todo)} images", flush=True)
        batches = [todo[i:i + a.bs] for i in range(0, len(todo), a.bs)]
        fetch = lambda bu: [io_pool.submit(load, os.path.join(a.out, ind, f"{u}.png")) for u in bu]
        nxt, saving = (fetch(batches[0]) if batches else []), []
        for j, bu in enumerate(batches):
            arr = np.stack([f.result() for f in nxt])
            if j + 1 < len(batches):
                nxt = fetch(batches[j + 1])
            t = torch.from_numpy(arr / 127.5 - 1.0).permute(0, 3, 1, 2).to(a.device)
            with torch.no_grad():
                y = vae.decode(vae.encode(t).latent_dist.mode()).sample
            y = ((y.float().clamp(-1, 1).permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            for f in saving:
                f.result()
            saving = [io_pool.submit(save, im, os.path.join(a.out, od, f"{u}.png")) for u, im in zip(bu, y)]
            if j % 500 == 0:
                print(f"  {j * a.bs + len(bu)}/{len(todo)}", flush=True)
        for f in saving:
            f.result()
    print("done", flush=True)
