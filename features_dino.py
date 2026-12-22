"""Self-supervised DINO ViT-S/16 embedding of every training image (RGB only), for the ProbCover baseline.

ProbCover (Yehuda et al., NeurIPS 2022) builds its delta-balls in a self-supervised feature space (SimCLR / DINO),
where nearby images are semantically alike. On our supervised ImageNet ResNet-34 global features the purity rule
collapses (delta 0.12, every ball holds only its own image), so ProbCover degenerates to random choice. This
script gives it the kind of features it was designed for: the CLS token of the official DINO ViT-S/16
(Caron et al. ICCV 2021, timm "vit_small_patch16_224.dino"), L2-normalised, 384-d.

The image is resized to 224 x 304 (NYU's 3:4 aspect, multiples of 16) with ImageNet normalisation.
No labels are used. About a minute on a T4.

  python features_dino.py --data data/nyuv2 --out cache/feats_dino.npz
"""
import argparse
import os

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = (304, 224)          # PIL (width, height)


def load(split_dir, i):
    img = Image.open(os.path.join(split_dir, "rgb", f"{i:04d}.png")).convert("RGB").resize(SIZE, Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def embed(data, split="train", batch=32, device=None):
    import timm
    import torch

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0,
                            dynamic_img_size=True).to(device).eval()
    split_dir = os.path.join(data, split)
    n = len(os.listdir(os.path.join(split_dir, "rgb")))
    out = []
    for s in range(0, n, batch):
        x = torch.from_numpy(np.stack([load(split_dir, i) for i in range(s, min(n, s + batch))])).to(device)
        with torch.no_grad():
            f = net(x).float()                                # B x 384 (CLS token)
        out.append((f / (f.norm(dim=-1, keepdim=True) + 1e-8)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    feat = embed(args.data, args.split)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, feat=feat)
    print(f"wrote {args.out}: {feat.shape}")


if __name__ == "__main__":
    main()
