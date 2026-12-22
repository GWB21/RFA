"""Check a rebuilt training set against ours (lists/train_pixel_sha256.csv).

The list holds the SHA-256 of the decoded pixels (RGB, 8 bit) of every training image, so the PNG compression level
does not matter. The crops (real/) must match exactly. The round trips (sd21_x1/, sd21_x2/) can differ slightly on
another GPU or PyTorch build; their count is reported for information.

    python scripts/check_train_set.py --data_root /data/rfa_train [--workers 8]
"""
import argparse
import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = ("real", "sd21_x1", "sd21_x2")


def pixel_sha256(path):
    if not os.path.exists(path):
        return None
    return hashlib.sha256(np.asarray(Image.open(path).convert("RGB"), np.uint8).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--list", default=os.path.join(HERE, "..", "lists", "train_pixel_sha256.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.list)))
    ok = True
    with ThreadPoolExecutor(a.workers) as ex:
        for f in FOLDERS:
            got = list(ex.map(lambda r: pixel_sha256(os.path.join(a.data_root, f, r["id"] + ".png")), rows))
            same = sum(g == r[f] for g, r in zip(got, rows))
            missing = sum(g is None for g in got)
            print(f"{f:8s}  same {same:6d}  different {len(rows) - same - missing:6d}  missing {missing:6d}  of {len(rows)}")
            if f == "real" and same != len(rows):
                ok = False
    print("crops match ours" if ok else "crops differ from ours: check the archives and the crop step")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
