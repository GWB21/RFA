"""Evaluate on the 67 test sets of the paper (8 benchmarks, 500 real and 500 generated images per set).

From images (needs the benchmarks, see DATA.md):
    python evaluate.py --weights <HF repo id or folder> --manifest lists/test_manifest.csv --data_root /data/rfa_test --save my_scores.npz
From released per-image scores (no images needed):
    python evaluate.py --scores scores/rfa_final.npz --manifest lists/test_manifest.csv

Metrics per set: bAcc at threshold 0.5 (mean of the accuracies on real and on generated images), AUROC, and the
false-positive rate on the real images. Groups as in the paper: the 11 recent generators (Table 1), the other 56 sets
by benchmark, and all 67 sets.
"""
import argparse
import csv
import os
from collections import OrderedDict

import numpy as np

RECENT11 = {("xaigd", g) for g in ("FLUX.1_dev", "FLUX.1_dev-iPhonePhoto", "SD_3", "SD_3.5L", "SD_3.5L-iPhonePhoto")} | \
           {("newt2i", g) for g in ("cogview4", "flux2", "krea", "qwen", "sana", "zimage")}
BENCHES = ["xaigd", "newt2i", "recon", "genimage", "synthbuster", "rajan_orig", "rajan_pp", "gan7"]


def auroc(r, f):
    """Mann-Whitney AUROC, ties counted as one half."""
    s = np.r_[r, f]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rk = np.empty(len(s)); rk[s.argsort(kind="mergesort")] = np.arange(1, len(s) + 1)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt)); np.add.at(sums, inv, rk); rk = (sums / cnt)[inv]
    return float((rk[len(r):].sum() - len(f) * (len(f) + 1) / 2) / (len(r) * len(f)))


def set_metrics(r, f, th=0.5):
    tnr, tpr = float((r < th).mean()), float((f >= th).mean())
    th1 = np.quantile(r, 0.99, method="higher")          # TPR@1%FPR: threshold at the 99th percentile of the real scores
    return {"bacc": (tnr + tpr) / 2, "auroc": auroc(r, f), "tpr1": float((f > th1).mean()), "fpr": 1 - tnr}


def read_manifest(path):
    sets = OrderedDict()
    for row in csv.DictReader(open(path)):
        sets.setdefault((row["bench"], row["set"]), ([], []))[int(row["label"])].append(row["relpath"])
    return sets


def score_images(weights, sets, data_root, device, bs, workers=8):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageFile
    from rfa.model import load_detector
    from rfa.transforms import eval_preprocess
    ImageFile.LOAD_TRUNCATED_IMAGES = True; Image.MAX_IMAGE_PIXELS = None
    model, cfg = load_detector(weights, device)
    uniq = sorted({p for r, f in sets.values() for p in r + f})
    missing = [p for p in uniq if not os.path.exists(os.path.join(data_root, p))]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(uniq)} images are missing under {data_root}, e.g. {missing[0]} (see DATA.md)")
    cache = {}
    read = lambda p: eval_preprocess(Image.open(os.path.join(data_root, p)), cfg["eval_crop"])
    chunks = [uniq[i:i + bs] for i in range(0, len(uniq), bs)]
    with torch.no_grad(), ThreadPoolExecutor(workers) as pool:
        ahead = [[pool.submit(read, p) for p in c] for c in chunks[:2]]  # threads read two batches ahead
        for j, chunk in enumerate(chunks):
            x = torch.stack([f.result() for f in ahead.pop(0)]).to(device)
            if j + 2 < len(chunks):
                ahead.append([pool.submit(read, p) for p in chunks[j + 2]])
            for p, s in zip(chunk, torch.sigmoid(model(x).float()).cpu().numpy()):
                cache[p] = float(s)
            if j % 50 == 0:
                print(f"  scored {j * bs + len(chunk)}/{len(uniq)}", flush=True)
    out = {}
    for (b, g), (r, f) in sets.items():
        out[f"{b}/{g}/real"] = np.array([cache[p] for p in r], np.float32)
        out[f"{b}/{g}/fake"] = np.array([cache[p] for p in f], np.float32)
    return out


def report(scores, sets):
    M = OrderedDict()
    for (b, g), (r, f) in sets.items():
        sr, sf = scores[f"{b}/{g}/real"], scores[f"{b}/{g}/fake"]
        assert len(sr) == len(r) and len(sf) == len(f), (b, g)
        M[(b, g)] = set_metrics(sr, sf)
    mean = lambda ks, k: float(np.mean([M[x][k] for x in ks]))
    print(f"{'benchmark':12s} {'set':26s} {'bAcc':>6s} {'AUROC':>6s} {'TPR@1%':>7s} {'FPR':>6s}")
    for (b, g), m in M.items():
        print(f"{b:12s} {g:26s} {m['bacc']:6.3f} {m['auroc']:6.3f} {m['tpr1']:7.3f} {m['fpr']:6.3f}")
    rec = [k for k in M if k in RECENT11]
    oth = [k for k in M if k not in RECENT11]
    print("\nrecent 11 generators:  bAcc {:.3f}  AUROC {:.3f}  TPR@1%FPR {:.3f}  real FPR {:.3f}".format(
        mean(rec, "bacc"), mean(rec, "auroc"), mean(rec, "tpr1"), mean(rec, "fpr")))
    print("other 56 sets, mean per benchmark:")
    for b in BENCHES:
        ks = [k for k in oth if k[0] == b]
        if ks:
            print(f"  {b:12s} ({len(ks):2d} sets)  bAcc {mean(ks, 'bacc'):.3f}  AUROC {mean(ks, 'auroc'):.3f}")
    print("all {} sets:  bAcc {:.3f}  AUROC {:.3f}".format(len(M), mean(list(M), "bacc"), mean(list(M), "auroc")))
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="lists/test_manifest.csv")
    ap.add_argument("--scores", default="", help="npz with keys <bench>/<set>/real|fake in manifest order")
    ap.add_argument("--weights", default="", help="HF repo id or folder (score the images instead)")
    ap.add_argument("--data_root", default="", help="folder that holds X-AIGD/, newT2I/, recon_test512/, GenImage/, ... (DATA.md)")
    ap.add_argument("--save", default="", help="write the per-image scores to this npz")
    ap.add_argument("--device", default="")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8, help="threads that read images")
    a = ap.parse_args()
    sets = read_manifest(a.manifest)
    if a.scores:
        z = np.load(a.scores); scores = {k: z[k] for k in z.files}
    else:
        if not (a.weights and a.data_root):
            raise SystemExit("give --scores, or --weights and --data_root")
        import torch
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        scores = score_images(a.weights, sets, a.data_root, dev, a.bs, a.workers)
        if a.save:
            np.savez_compressed(a.save, **scores); print(f"saved {a.save}")
    report(scores, sets)
