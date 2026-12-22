"""RFA detector.

DINOv2-B/14 with registers whose patch embedding is resampled from 14x14 to 7x7 (Patch Resampling),
followed by a linear head on the CLS token. The network returns a logit; sigmoid(logit) >= 0.5 means "generated".
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

BACKBONE_ID = "facebook/dinov2-with-registers-base"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resample_patch_embedding(backbone, patch):
    """Resample the pretrained patch-embedding kernel (14x14) to patch x patch and set the stride to patch.

    The kernel is resized with bicubic interpolation and scaled by (14 / patch)^2, so that a constant
    input gives the same response as before (FlexiViT-style resampling). The position embeddings are
    interpolated to the new token grid at every forward pass (interpolate_pos_encoding=True).
    """
    pe = backbone.embeddings.patch_embeddings
    conv = pe.projection
    k = conv.kernel_size[0]
    if k == patch:
        return backbone
    w = conv.weight.data
    w2 = F.interpolate(w, size=(patch, patch), mode="bicubic", align_corners=False) * (k * k) / (patch * patch)
    new = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=patch, stride=patch)
    new.weight.data.copy_(w2)
    new.bias.data.copy_(conv.bias.data)
    pe.projection = new.to(w.device)
    pe.patch_size = (patch, patch)
    backbone.config.patch_size = patch
    return backbone


def round_to_tf32(t):
    """Round a float32 tensor to the nearest TF32 value (10-bit mantissa), keeping dtype float32."""
    bits = t.contiguous().view(torch.int32)
    return ((bits + 0x1000) & ~0x1FFF).view(torch.float32)


class TF32PatchConv(nn.Conv2d):
    """Patch-embedding convolution whose inputs and weights are rounded to TF32 in evaluation mode.

    The scores in the paper were computed on GPUs where PyTorch's default (torch.backends.cudnn.allow_tf32 = True)
    runs this convolution in TF32. Other GPUs and the CPU run it in full float32, which moves the scores of some
    images by up to a few hundredths. Rounding explicitly gives the scores of the paper on any device.
    Training (autocast in bfloat16) is not affected.
    """

    def forward(self, x):
        if self.training or x.dtype != torch.float32 or torch.is_autocast_enabled(x.device.type):
            return super().forward(x)
        return self._conv_forward(round_to_tf32(x), round_to_tf32(self.weight), self.bias)


class RFADetector(nn.Module):
    """Input: Bx3xHxW tensor in [-1, 1] (see rfa.transforms). Output: B logits."""

    def __init__(self, patch=7, input_res=224, backbone=BACKBONE_ID, pretrained=True,
                 backbone_config=None, grad_ckpt=False, tf32_patch_embedding=True):
        super().__init__()
        if pretrained:
            self.bb = Dinov2WithRegistersModel.from_pretrained(backbone)
        else:
            cfg = (Dinov2WithRegistersConfig(**backbone_config) if backbone_config
                   else Dinov2WithRegistersConfig.from_pretrained(backbone))
            self.bb = Dinov2WithRegistersModel(cfg)
        self.backbone_id = backbone
        self.backbone_config = {k: v for k, v in self.bb.config.to_dict().items() if k != "_name_or_path"}   # patch 14: 37x37 position grid
        resample_patch_embedding(self.bb, patch)
        self.tf32_patch_embedding = tf32_patch_embedding
        if tf32_patch_embedding:
            self.bb.embeddings.patch_embeddings.projection.__class__ = TF32PatchConv   # same parameters and names
        if grad_ckpt:
            self.bb.gradient_checkpointing_enable()
        self.head = nn.Linear(self.bb.config.hidden_size, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.patch = patch
        self.input_res = input_res

    def forward(self, x):
        x = (x + 1) / 2
        if x.shape[-1] != self.input_res or x.shape[-2] != self.input_res:
            x = F.interpolate(x, size=(self.input_res, self.input_res), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        out = self.bb(pixel_values=x, interpolate_pos_encoding=True)
        return self.head(out.pooler_output).squeeze(-1)


def model_config(model, eval_crop=224):
    """Everything needed to rebuild the network without downloading the pretrained backbone."""
    return {"model": "rfa", "backbone": model.backbone_id, "backbone_config": model.backbone_config, "patch": model.patch,
            "input_res": model.input_res, "tf32_patch_embedding": model.tf32_patch_embedding,
            "eval_crop": eval_crop, "output": "logit", "threshold": 0.5}


def save_detector(model, out_dir, eval_crop=224):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(model_config(model, eval_crop=eval_crop), f, indent=2)


def _resolve(weights):
    """Local folder with config.json + model.safetensors, a Hugging Face model repo id ("org/name"),
    or a folder inside such a repo ("org/name/seed1")."""
    if os.path.isdir(weights):
        return os.path.join(weights, "config.json"), os.path.join(weights, "model.safetensors")
    from huggingface_hub import hf_hub_download
    parts = weights.strip("/").split("/")
    repo, sub = "/".join(parts[:2]), ("/".join(parts[2:]) or None)
    return (hf_hub_download(repo, "config.json", subfolder=sub),
            hf_hub_download(repo, "model.safetensors", subfolder=sub))


def load_detector(weights, device="cpu"):
    """Returns (model in eval mode, config dict)."""
    from safetensors.torch import load_file
    cfg_path, w_path = _resolve(weights)
    cfg = json.load(open(cfg_path))
    model = RFADetector(patch=cfg["patch"], input_res=cfg["input_res"], backbone=cfg["backbone"],
                        pretrained=False, backbone_config=cfg["backbone_config"],
                        tf32_patch_embedding=cfg.get("tf32_patch_embedding", True))
    model.load_state_dict(load_file(w_path), strict=True)
    return model.to(device).eval(), cfg
