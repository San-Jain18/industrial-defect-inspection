"""
Project 2 - Step 1: Unsupervised defect detection with PatchCore (from scratch)
-------------------------------------------------------------------------------
Real-world problem: in a factory you have THOUSANDS of good parts and only a
handful of defective ones - and every new defect type looks different.
So we don't train a "defect classifier". We learn what NORMAL looks like and
flag anything that deviates. This is exactly how modern industrial
inspection (wafers, PCBs, machined parts) starts.

PatchCore (Roth et al., CVPR 2022) in 4 ideas:
  1. A CNN pretrained on ImageNet already gives good local texture features.
  2. Take mid-level feature maps (layer2 + layer3) -> one feature per image patch.
  3. Store patch features of GOOD images in a "memory bank"; shrink it with
     greedy coreset sampling (keep the most diverse ~1%).
  4. At test time: anomaly score of a patch = distance to its nearest normal patch.
     Max over patches = image score. The 28x28 patch scores = defect heatmap.

Run (CPU is fine, a GPU is faster):
  python step1_patchcore.py --data /path/to/mvtec_anomaly_detection --category bottle

Outputs (results/<category>/):
  metrics.txt         image AUROC, pixel AUROC, latency
  heatmaps/*.png      input | heatmap overlay | ground-truth mask
  memory_bank.pt      learned "normal" model (reused in later steps)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from tqdm import tqdm

RESIZE, CROP = 256, 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- data ----
def _resize_crop(img, interp):
    img = cv2.resize(img, (RESIZE, RESIZE), interpolation=interp)
    o = (RESIZE - CROP) // 2
    return img[o:o + CROP, o:o + CROP]


def load_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = _resize_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return rgb, torch.from_numpy(x.transpose(2, 0, 1))


def load_mask(path):
    if path is None or not Path(path).exists():
        return np.zeros((CROP, CROP), dtype=np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (_resize_crop(m, cv2.INTER_NEAREST) > 127).astype(np.uint8)


def list_mvtec(root, category):
    """MVTec AD layout: <cat>/train/good, <cat>/test/<type>, <cat>/ground_truth/<type>."""
    base = Path(root) / category
    train = sorted((base / "train" / "good").glob("*.png"))
    test = []
    for d in sorted((base / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            mask = None if d.name == "good" else base / "ground_truth" / d.name / f"{p.stem}_mask.png"
            test.append((p, d.name, mask))
    if not train or not test:
        raise SystemExit(f"No images found under {base}. Check --data and --category.")
    return train, test


# ------------------------------------------------------------- features ----
class PatchFeatures(nn.Module):
    """WideResNet50 layer2 + layer3, locally averaged -> one vector per patch."""

    def __init__(self, out_dim=512):
        super().__init__()
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2, self.layer3 = m.layer2, m.layer3
        self.out_dim = out_dim

    @torch.no_grad()
    def forward(self, x):                                   # x: B,3,224,224
        f2 = self.layer2(self.stem(x))                      # B,512,28,28
        f3 = self.layer3(f2)                                # B,1024,14,14
        f2 = F.avg_pool2d(f2, 3, 1, 1)                      # neighbourhood context
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)                      # B,1536,28,28
        B, C, H, W = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, C)         # (B*H*W),1,C
        f = F.adaptive_avg_pool1d(f, self.out_dim).squeeze(1)   # reduce channels
        return f.reshape(B, H, W, self.out_dim)


def extract(model, paths, batch=8):
    out = []
    for i in tqdm(range(0, len(paths), batch), desc="features"):
        x = torch.stack([load_image(p)[1] for p in paths[i:i + batch]]).to(DEVICE)
        out.append(model(x).cpu())
    return torch.cat(out)                                   # N,28,28,D


# --------------------------------------------------------------- coreset ---
def greedy_coreset(feats, ratio, proj_dim=128, seed=0):
    """Pick a small, diverse subset: repeatedly add the point FARTHEST from the
    already-picked set. Random projection makes the distance math cheap."""
    n = feats.shape[0]
    k = max(1, int(n * ratio))
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=g) / proj_dim ** 0.5
    z = (feats @ proj).to(DEVICE)
    first = int(torch.randint(n, (1,), generator=g))
    idx = [first]
    min_d = torch.cdist(z, z[first:first + 1]).squeeze(1)
    for _ in tqdm(range(k - 1), desc=f"coreset {n}->{k}"):
        i = int(torch.argmax(min_d))
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return feats[torch.tensor(idx)]


# --------------------------------------------------------------- scoring ---
def anomaly_map(feat_map, bank):
    """feat_map: 28,28,D -> per-pixel anomaly map 224x224 (smoothed)."""
    H, W, D = feat_map.shape
    d = torch.cdist(feat_map.reshape(-1, D).to(DEVICE), bank)   # patches x bank
    s = d.min(dim=1).values.reshape(1, 1, H, W)
    s = F.interpolate(s, size=(CROP, CROP), mode="bilinear", align_corners=False)
    return gaussian_filter(s.squeeze().cpu().numpy(), sigma=4)


def save_viz(rgb, amap, mask, vmin, vmax, path, title):
    norm = np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)
    gt = bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gt, contours, -1, (0, 255, 0), 2)
    panel = np.hstack([bgr, overlay, gt])
    cv2.putText(panel, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), panel)


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing MVTec categories")
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--coreset", type=float, default=0.01, help="fraction of patches kept")
    ap.add_argument("--dim", type=int, default=512, help="feature size (1024 = closer to paper, more RAM)")
    ap.add_argument("--viz", type=int, default=4, help="heatmaps to save per defect type")
    args = ap.parse_args()

    out = Path("results") / args.category
    (out / "heatmaps").mkdir(parents=True, exist_ok=True)
    train, test = list_mvtec(args.data, args.category)
    print(f"{args.category}: {len(train)} good train images, {len(test)} test images, device={DEVICE}")

    model = PatchFeatures(args.dim).to(DEVICE)

    # 1) learn "normal"
    t = time.perf_counter()
    feats = extract(model, train).reshape(-1, args.dim)
    bank = greedy_coreset(feats, args.coreset).to(DEVICE)
    fit_s = time.perf_counter() - t
    torch.save({"bank": bank.cpu(), "dim": args.dim}, out / "memory_bank.pt")
    print(f"memory bank: {tuple(bank.shape)}  (built in {fit_s:.0f}s)")

    # 2) score test images
    img_scores, img_labels, maps, masks, rgbs, latencies = [], [], [], [], [], []
    for p, dtype, mpath in tqdm(test, desc="test"):
        rgb, x = load_image(p)
        t = time.perf_counter()
        amap = anomaly_map(model(x[None].to(DEVICE))[0].cpu(), bank)
        latencies.append(time.perf_counter() - t)
        img_scores.append(float(amap.max()))
        img_labels.append(0 if dtype == "good" else 1)
        maps.append(amap)
        masks.append(load_mask(mpath))
        rgbs.append(rgb)

    # 3) metrics
    img_auroc = roc_auc_score(img_labels, img_scores)
    pix_auroc = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                              np.concatenate([a.ravel() for a in maps]))
    lat_ms = 1000 * np.median(latencies[1:] if len(latencies) > 1 else latencies)
    report = (f"category      {args.category}\n"
              f"image AUROC   {img_auroc:.4f}   (is the part defective?)\n"
              f"pixel AUROC   {pix_auroc:.4f}   (where is the defect?)\n"
              f"latency       {lat_ms:.1f} ms/image on {DEVICE}\n"
              f"memory bank   {bank.shape[0]} patches x {bank.shape[1]} dims\n")
    print("\n" + report)
    (out / "metrics.txt").write_text(report)

    # 4) heatmaps (same colour scale for every image so they're comparable)
    vmin, vmax = np.percentile(np.stack(maps), [1, 99.9])
    shown = {}
    for (p, dtype, _), rgb, amap, mask, s in zip(test, rgbs, maps, masks, img_scores):
        if shown.get(dtype, 0) >= args.viz:
            continue
        shown[dtype] = shown.get(dtype, 0) + 1
        save_viz(rgb, amap, mask, vmin, vmax, out / "heatmaps" / f"{dtype}_{p.stem}.png",
                 f"{dtype}  score={s:.2f}")
    print(f"Saved heatmaps to {out / 'heatmaps'}")


if __name__ == "__main__":
    main()