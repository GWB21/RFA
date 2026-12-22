"""Train the final RFA detector (paper, Section 4 and Appendix B).

    python train.py --data_root data/rfa_train --train_ids lists/train_ids.txt --val_ids lists/val_ids.txt --out runs/rfa

Settings of the released model: DINOv2-B/14 with registers, patch resampled to 7, CLS token, full fine-tuning,
AdamW (weight decay 1e-4), head lr 1e-4, backbone lr 3e-5 with layer-wise decay 0.75, cosine schedule,
batch 16, 16 epochs of 60,000 samples each, bf16 autocast, class-weighted BCE (real weight 2), last weights kept.
The held-out ids are scored after every epoch for logging only; they do not select the checkpoint.
"""
import argparse
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler

from rfa.data import RFATrainSet, read_ids
from rfa.model import RFADetector, save_detector

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--train_ids", required=True)
ap.add_argument("--val_ids", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=16)
ap.add_argument("--samples_per_epoch", type=int, default=60000)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4, help="head learning rate")
ap.add_argument("--backbone_lr", type=float, default=3e-5, help="learning rate of the last transformer block")
ap.add_argument("--llrd", type=float, default=0.75, help="layer-wise decay of the backbone learning rate")
ap.add_argument("--weight_decay", type=float, default=1e-4)
ap.add_argument("--w_real", type=float, default=2.0, help="loss weight of real samples (3 items per id: 1 real, 2 fake)")
ap.add_argument("--patch", type=int, default=7)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (smoke test); 0 = full run")
ap.add_argument("--device", default="cuda")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = args.device
torch.manual_seed(args.seed)

model = RFADetector(patch=args.patch, grad_ckpt=True).to(dev)

# layer-wise learning rates: the last block gets backbone_lr, each block below is multiplied by llrd,
# and parameters outside the blocks (embeddings, final layer norm) get the lowest rate
named_bb = [(n, p) for n, p in model.named_parameters() if n.startswith("bb.")]
head = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
layer_of = lambda n: int(m.group(1)) if (m := re.search(r"\.layers?\.(\d+)\.", n)) else -1
L = max([layer_of(n) for n, _ in named_bb] + [-1])
groups = {}
for n, p in named_bb:
    i = layer_of(n)
    groups.setdefault((L - i) if i >= 0 else (L + 1), []).append(p)
param_groups = [{"params": ps, "lr": args.backbone_lr * (args.llrd ** d)} for d, ps in sorted(groups.items())]
opt = torch.optim.AdamW(param_groups + [{"params": head, "lr": args.lr}], weight_decay=args.weight_decay)

train_set = RFATrainSet(args.data_root, read_ids(args.train_ids), train=True)
dl = DataLoader(train_set, batch_size=args.bs, sampler=RandomSampler(train_set, replacement=False, num_samples=args.samples_per_epoch),
                num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
val_dl = None
if args.val_ids:
    val_dl = DataLoader(RFATrainSet(args.data_root, read_ids(args.val_ids), train=False), batch_size=64, num_workers=min(4, args.workers))
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))
use_cuda = dev.startswith("cuda")
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda)
if use_cuda:
    torch.backends.cudnn.benchmark = True
print(f"train items {len(train_set)} | steps/epoch {len(dl)} | epochs {args.epochs} | lr groups {len(param_groups) + 1}", flush=True)


@torch.no_grad()
def validate():
    model.eval(); P, Y = [], []
    for x, y in val_dl:
        with amp():
            P.append(torch.sigmoid(model(x.to(dev)).float()).cpu()); Y.append(y)
    p, y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    tpr, fpr = float((p[y > 0] >= 0.5).mean()), float((p[y == 0] >= 0.5).mean())
    model.train()
    return 0.5 * (tpr + 1 - fpr), fpr


step = 0
for ep in range(args.epochs):
    model.train(); t0 = time.time(); tot = 0.0
    for x, y in dl:
        opt.zero_grad()
        x, y = x.to(dev), y.to(dev)
        with amp():
            logit = model(x).float()
            w = torch.where(y > 0, torch.ones_like(y), torch.full_like(y, args.w_real))
            loss = (w * nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")).sum() / w.sum()
        loss.backward(); opt.step(); sch.step(); step += 1; tot += float(loss.detach())
        if step % 200 == 0:
            print(f"  ep {ep + 1} step {step} loss {tot / ((step - 1) % len(dl) + 1):.4f} lr {opt.param_groups[-1]['lr']:.2e} {(time.time() - t0) / 60:.1f} min", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    msg = f"epoch {ep + 1}/{args.epochs} train loss {tot / max(1, (step - 1) % len(dl) + 1):.4f} {(time.time() - t0) / 60:.1f} min"
    if val_dl is not None:
        ba, fpr = validate(); msg += f" | held-out bAcc {ba:.4f} (real FPR {fpr:.4f})"
    print(msg, flush=True)
    if args.max_steps and step >= args.max_steps:
        break

model.eval()
save_detector(model, args.out)
print(f"saved {args.out}/model.safetensors and config.json", flush=True)
