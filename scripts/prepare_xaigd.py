"""Put the X-AIGD images of the test sets where lists/test_manifest.csv expects them.

Inputs (see DATA.md):
  --xaigd_dir  local copy of the Hugging Face dataset Coxy7/X-AIGD (the data/*test*.parquet files are enough)
  --real_dir   real photographs from X-AIGD's download_real_images.py (files <uid>.<format>), or from X-AIGD-real
Output under --data_root:
  X-AIGD/fake/<set>/<uid>__<set>.png   generated images of the 13 X-AIGD sets (bytes copied from the parquet files;
                                       set <set> is the parquet generator "<set>-raw")
  X-AIGD/real/<uid>.<format>           the real photographs used by the X-AIGD and newT2I sets (symbolic links by default)
The reconstruction sets start from the same photographs (scripts/build_recon_test_sets.py).
"""
import argparse
import csv
import glob
import os
import shutil
from collections import defaultdict

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--xaigd_dir", required=True)
ap.add_argument("--real_dir", required=True)
ap.add_argument("--data_root", required=True)
ap.add_argument("--manifest", default=os.path.join(HERE, "..", "lists", "test_manifest.csv"))
ap.add_argument("--copy", action="store_true", help="copy the real photographs instead of linking them")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.manifest)))
fakes = defaultdict(dict)                       # parquet generator -> {uid: relpath}
reals = set()
for r in rows:
    p = r["relpath"]
    if p.startswith("X-AIGD/fake/"):
        name, suffix = os.path.basename(p), f"__{r['set']}.png"
        assert name.endswith(suffix), p
        fakes[r["set"] + "-raw"][name[:-len(suffix)]] = p     # uids may themselves contain "_" or "__"
    elif p.startswith("X-AIGD/real/"):
        reals.add(p)

need = sum(len(v) for v in fakes.values()); done = 0
for f in sorted(glob.glob(os.path.join(a.xaigd_dir, "data", "*test*.parquet"))):
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["uid", "generator"])
        U, G = t.column("uid").to_pylist(), t.column("generator").to_pylist()
        idx = [i for i, (u, g) in enumerate(zip(U, G)) if u in fakes.get(g, {})]
        if not idx:
            continue
        img = pf.read_row_group(rg, columns=["image"]).column("image")
        for i in idx:
            dst = os.path.join(a.data_root, fakes[G[i]][U[i]])
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                open(dst, "wb").write(img[i].as_py()["bytes"])
            done += 1
    print(f"  {os.path.basename(f)}: {done}/{need}", flush=True)
print(f"generated images: {done} / {need}")

missing = 0
for p in sorted(reals):
    src = os.path.join(a.real_dir, os.path.basename(p)); dst = os.path.join(a.data_root, p)
    if not os.path.exists(src):
        missing += 1; continue
    if os.path.lexists(dst):
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst) if a.copy else os.symlink(os.path.abspath(src), dst)
print(f"real photographs: {len(reals) - missing} / {len(reals)}" + (f" ({missing} missing: request X-AIGD-real, see DATA.md)" if missing else ""))
