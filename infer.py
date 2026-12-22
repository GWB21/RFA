"""Score images with the RFA detector.

    python infer.py --weights <HF repo id or local folder> --input photo.jpg            # one image
    python infer.py --weights <...> --input folder/ --out scores.csv                    # every image in a folder

The score is P(generated) in [0, 1]; the paper calls an image generated when the score is at least 0.5.
"""
import argparse
import csv
import os

import torch
from PIL import Image, ImageFile

from rfa.model import load_detector
from rfa.transforms import eval_preprocess

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def list_images(path):
    if os.path.isfile(path):
        return [path]
    out = []
    for r, _, fs in os.walk(path):
        out += [os.path.join(r, f) for f in sorted(fs) if f.lower().endswith(EXT)]
    return sorted(out)


@torch.no_grad()
def score_paths(model, paths, crop=224, device="cpu", bs=32):
    scores = []
    for i in range(0, len(paths), bs):
        x = torch.stack([eval_preprocess(Image.open(p), crop) for p in paths[i:i + bs]]).to(device)
        scores += torch.sigmoid(model(x).float()).cpu().tolist()
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Hugging Face model repo id or a folder with config.json and model.safetensors")
    ap.add_argument("--input", required=True, help="an image file or a folder")
    ap.add_argument("--out", default="", help="CSV file (path, score, prediction); printed when empty")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    model, cfg = load_detector(a.weights, a.device)
    paths = list_images(a.input)
    s = score_paths(model, paths, cfg["eval_crop"], a.device, a.bs)
    rows = [(p, f"{v:.6f}", "generated" if v >= cfg["threshold"] else "real") for p, v in zip(paths, s)]
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "score", "prediction"]); w.writerows(rows)
        print(f"{len(rows)} images -> {a.out}")
    else:
        for r in rows:
            print("\t".join(r))
