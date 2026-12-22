"""Rebuild the 12 reconstruction test sets (paper, Appendix A). They are made from X-AIGD test photographs,
whose licenses do not allow us to redistribute them, so they are rebuilt here.

Needs: the X-AIGD real photographs (scripts/prepare_xaigd.py), a GPU, and for the two LlamaGen sets a clone of
https://github.com/FoundationVision/LlamaGen (--llamagen_repo).

    python scripts/build_recon_test_sets.py --real_dir <X-AIGD real photographs> --data_root /data/rfa_test

Output under --data_root:
  recon_test512/src/<uid>.png                512x512 center crop of the photograph (the real side of every set)
  recon_test512/<key>/<uid>.png              one encode-decode round trip with autoencoder <key>
  recon_test512_control_sr/sr4_d4/<uid>.png  control without an autoencoder: bicubic 1/4, then Real-ESRGAN x4
Precisions follow the files scored in the paper (32-bit where listed, otherwise 16-bit on the GPU). Results of
16-bit decoders can differ in a few pixel values across GPUs and library versions.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
F32, F16 = torch.float32, torch.float16

# key: (kind, Hugging Face repo, subfolder, dtype)
AE = {
    "sd14":     ("kl", "CompVis/stable-diffusion-v1-4", "vae", F32),
    "sd_ftmse": ("kl", "stabilityai/sd-vae-ft-mse", None, F16),
    "sdxl":     ("kl", "stabilityai/sdxl-vae", None, F32),
    "flux":     ("kl", "black-forest-labs/FLUX.1-dev", "vae", F16),
    "cogview4": ("kl", "THUDM/CogView4-6B", "vae", F16),
    "qwen":     ("qwen", "Qwen/Qwen-Image", "vae", F16),
    "flux2":    ("kl2", "black-forest-labs/FLUX.2-klein-4B", "vae", F32),
    "sana_dc":  ("dc", "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", None, F16),   # = the vae of SANA 1.5
    "emu3_vq":  ("vq", "BAAI/Emu3-VisionTokenizer", None, F32),
    "lg_f8":    ("lg", "FoundationVision/LlamaGen", "vq_ds8_c2i.pt", F32),
    "lg_f16":   ("lg", "FoundationVision/LlamaGen", "vq_ds16_c2i.pt", F32),
}
REALESRGAN = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

ap = argparse.ArgumentParser()
ap.add_argument("--real_dir", required=True, help="X-AIGD real photographs, files <uid>.<format>")
ap.add_argument("--data_root", required=True)
ap.add_argument("--manifest", default=os.path.join(HERE, "..", "lists", "test_manifest.csv"))
ap.add_argument("--sets", default=",".join(list(AE) + ["sr4_d4"]))
ap.add_argument("--llamagen_repo", default="")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
dev = a.device
R = os.path.join(a.data_root, "recon_test512")

uids = sorted({os.path.splitext(os.path.basename(r["relpath"]))[0] for r in csv.DictReader(open(a.manifest))
               if r["relpath"].startswith("recon_test512")})
print(f"{len(uids)} photographs", flush=True)

# 1. real side: 512x512 center crop, no resampling
os.makedirs(f"{R}/src", exist_ok=True)
files = {os.path.splitext(f)[0]: f for f in os.listdir(a.real_dir)}
for u in uids:
    dst = f"{R}/src/{u}.png"
    if os.path.exists(dst):
        continue
    if u not in files:
        raise SystemExit(f"photograph {u} is missing in {a.real_dir}")
    arr = np.asarray(Image.open(os.path.join(a.real_dir, files[u])).convert("RGB"), np.float32)
    H, W = arr.shape[:2]; t, l = (H - 512) // 2, (W - 512) // 2
    Image.fromarray(arr[t:t + 512, l:l + 512].astype(np.uint8)).save(dst)


def load(key):
    kind, repo, sub, dt = AE[key]
    kw = {"subfolder": sub} if sub else {}
    if kind == "kl":
        from diffusers import AutoencoderKL
        m = AutoencoderKL.from_pretrained(repo, torch_dtype=dt, **kw).to(dev).eval()
        return lambda t: m.decode(m.encode(t.to(dt)).latent_dist.mode()).sample
    if kind == "kl2":
        from diffusers import AutoencoderKLFlux2
        m = AutoencoderKLFlux2.from_pretrained(repo, torch_dtype=dt, **kw).to(dev).eval()
        return lambda t: m.decode(m.encode(t.float()).latent_dist.mode()).sample
    if kind == "qwen":
        from diffusers import AutoencoderKLQwenImage
        m = AutoencoderKLQwenImage.from_pretrained(repo, torch_dtype=dt, **kw).to(dev).eval()
        return lambda t: m.decode(m.encode(t.to(dt).unsqueeze(2)).latent_dist.mode()).sample.squeeze(2)
    if kind == "dc":
        from diffusers import AutoencoderDC
        m = AutoencoderDC.from_pretrained(repo, torch_dtype=dt, **kw).to(dev).eval()
        return lambda t: m.decode(m.encode(t.to(dt)).latent).sample
    if kind == "vq":
        from transformers import AutoModel           # 32-bit: 16-bit breaks the causal 3D convolutions
        m = AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=F32).to(dev).eval()
        return lambda t: m.decode(m.encode(t.float()))
    if kind == "lg":
        if not a.llamagen_repo:
            raise SystemExit("--llamagen_repo (a clone of github.com/FoundationVision/LlamaGen) is needed for " + key)
        sys.path.insert(0, a.llamagen_repo)
        from huggingface_hub import hf_hub_download
        from tokenizer.tokenizer_image.vq_model import VQ_models
        m = VQ_models["VQ-8" if key == "lg_f8" else "VQ-16"](codebook_size=16384, codebook_embed_dim=8)
        sd = torch.load(hf_hub_download(repo, sub), map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model"] if "model" in sd else sd); m = m.to(dev).eval()
        return lambda t: m(t.float())[0]
    raise ValueError(key)


for key in a.sets.split(","):
    if key == "sr4_d4":
        sys.path.insert(0, HERE)
        from rrdbnet import RRDBNet
        out = os.path.join(a.data_root, "recon_test512_control_sr", "sr4_d4"); os.makedirs(out, exist_ok=True)
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        sd = torch.hub.load_state_dict_from_url(REALESRGAN, map_location="cpu")
        net.load_state_dict(sd.get("params_ema", sd.get("params", sd)), strict=True); net = net.to(dev).eval()
        for u in [u for u in uids if not os.path.exists(f"{out}/{u}.png")]:
            lo = Image.open(f"{R}/src/{u}.png").convert("RGB").resize((128, 128), Image.BICUBIC)
            t = torch.from_numpy(np.asarray(lo, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                y = net(t)
            Image.fromarray((y[0].permute(1, 2, 0).clamp(0, 1).float().cpu().numpy() * 255).astype(np.uint8)).save(f"{out}/{u}.png")
        print("sr4_d4 done", flush=True); continue
    out = f"{R}/{key}"; os.makedirs(out, exist_ok=True)
    todo = [u for u in uids if not os.path.exists(f"{out}/{u}.png")]
    if not todo:
        continue
    rt = load(key)
    for u in todo:
        x = np.asarray(Image.open(f"{R}/src/{u}.png"), np.float32)
        t = torch.from_numpy(x / 127.5 - 1.0).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            y = rt(t)
        y = (y[0].permute(1, 2, 0).clamp(-1, 1).float().cpu().numpy() + 1) * 127.5
        Image.fromarray(y.clip(0, 255).astype(np.uint8)).save(f"{out}/{u}.png")
    print(f"{key} done ({len(todo)})", flush=True)
    del rt; torch.cuda.empty_cache()
