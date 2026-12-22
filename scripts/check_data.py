"""Compare a local copy of the test images with lists/test_sha256.csv (size and SHA-256 of every file we scored).

    python scripts/check_data.py --data_root DATA_ROOT [--out differences.csv]

Prints, per benchmark folder, how many files are missing and how many differ. A different file is not necessarily a
problem (for example a re-encoded web photograph or a 16-bit decoder output), but it explains small differences from
the released per-image scores.
"""
import argparse
import collections
import csv
import hashlib
import os
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def _check(args):
    root, rel, size, sha = args
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        return rel, "missing"
    if os.path.getsize(p) != int(size):
        return rel, "different"
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return rel, "same" if d.hexdigest() == sha else "different"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--hashes", default=os.path.join(HERE, "..", "lists", "test_sha256.csv"))
    ap.add_argument("--out", default="", help="write the missing and different files to this csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [(a.data_root, r["relpath"], r["bytes"], r["sha256"]) for r in csv.DictReader(open(a.hashes))]
    with Pool(a.workers) as pool:
        res = pool.map(_check, rows, chunksize=64)
    count = collections.Counter()
    for rel, status in res:
        top = rel.split("/")[0] + ("/" + rel.split("/")[1] if rel.startswith("X-AIGD/") else "")
        count[(top, status)] += 1
    for top in sorted({t for t, _ in count}):
        print(f"{top:28s} same {count[(top, 'same')]:6d}  different {count[(top, 'different')]:5d}  missing {count[(top, 'missing')]:5d}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "status"])
            w.writerows(r for r in res if r[1] != "same")


if __name__ == "__main__":
    main()
