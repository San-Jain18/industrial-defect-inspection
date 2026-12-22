"""
Project 2 - Step 4: Train your OWN network - a convolutional autoencoder
------------------------------------------------------------------------
Steps 1-3 used a FROZEN network (no training). Here we train one from scratch.

Idea: an autoencoder squeezes an image through a small "bottleneck" and
rebuilds it. Trained ONLY on good parts, it learns to rebuild "normal".
Shown a defect it has never seen, it rebuilds it badly (it "repairs" the
crack into normal glass). So:

        reconstruction error  |input - output|  =  anomaly heatmap

This is the full deep-learning loop you'll use everywhere:
  dataset -> augmentation -> model -> loss -> optimiser -> epochs -> validation
  -> save best checkpoint -> evaluate (same AUROC metrics as Step 1)

Run (CPU ok, ~5-15 min for bottle):
  python step4_autoencoder.py --data data --category bottle
  python step4_autoencoder.py --data data --category bottle --epochs 200 --size 128

Outputs (results/<category>/step4/):
  metrics.txt             image / pixel AUROC -> compare with PatchCore (Step 1)
  loss_curve.png          train vs validation loss (watch for over/under-fitting)
  recon/*.png             input | reconstruction | error map | ground truth
  autoencoder.pt          trained weights
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from step1_patchcore import CROP, DEVICE, list_mvtec, load_image, load_mask


# ---------------------------------------------------------------- data -----
class GoodImages(Dataset):
    """Good images as float tensors in [0,1], resized to `size`. Light augmentation."""

    def __init__(self, paths, size, augment):
        self.imgs = [cv2.resize(load_image(p)[0], (size, size), interpolation=cv2.INTER_AREA)
                     for p in paths]                   # cache in RAM: dataset is small
        self.augment = augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i].astype(np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                img = img[:, ::-1]                       # horizontal flip
            if random.random() < 0.5:
                img = img[::-1, :]                       # vertical flip
            img = np.clip(img * random.uniform(0.9, 1.1), 0, 1)   # brightness jitter
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


# --------------------------------------------------------------- model -----
def down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))


def up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU())


class ConvAutoencoder(nn.Module):
    """128x128x3 -> 8x8xlatent (bottleneck) -> 128x128x3."""

    def __init__(self, latent=64):
        super().__init__()
        self.encoder = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256),
                                     nn.Conv2d(256, latent, 1))          # the bottleneck
        self.decoder = nn.Sequential(nn.Conv2d(latent, 256, 1), nn.ReLU(),
                                     up(256, 128), up(128, 64), up(64, 32),
                                     nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ------------------------------------------------------------ training -----
def run_epoch(model, loader, opt=None):
    train = opt is not None
    model.train(train)
    total = 0.0
    with torch.set_grad_enabled(train):
        for x in loader:
            x = x.to(DEVICE)
            loss = F.mse_loss(model(x), x)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
    return total / len(loader.dataset)


def error_map(model, rgb, size):
    """Per-pixel reconstruction error, resized to the 224x224 mask grid."""
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEVICE)
    with torch.no_grad():
        rec = model(t)[0].cpu().numpy().transpose(1, 2, 0)
    err = np.abs(x - rec).mean(axis=2)                    # average over colour channels
    err = cv2.resize(err, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(err, sigma=4), (rec * 255).astype(np.uint8)


# ---------------------------------------------------------------- main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--size", type=int, default=128, help="training resolution (multiple of 16)")
    ap.add_argument("--latent", type=int, default=64, help="bottleneck channels: smaller = stronger squeeze")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--viz", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    out = Path("results") / args.category / "step4"
    (out / "recon").mkdir(parents=True, exist_ok=True)
    train, test = list_mvtec(args.data, args.category)
    random.Random(0).shuffle(train)
    n_val = max(4, len(train) // 10)
    val_paths, train_paths = train[:n_val], train[n_val:]

    train_dl = DataLoader(GoodImages(train_paths, args.size, True), args.batch, shuffle=True)
    val_dl = DataLoader(GoodImages(val_paths, args.size, False), args.batch)
    model = ConvAutoencoder(args.latent).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(train_paths)} train / {len(val_paths)} val good images, "
          f"{n_params / 1e6:.2f} M parameters, device={DEVICE}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    hist, best = {"train": [], "val": []}, float("inf")
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, opt)
        va = run_epoch(model, val_dl)
        sched.step()
        hist["train"].append(tr)
        hist["val"].append(va)
        if va < best:                                    # keep the best checkpoint
            best = va
            torch.save(model.state_dict(), out / "autoencoder.pt")
        if ep == 1 or ep % 10 == 0:
            print(f"epoch {ep:>4}  train {tr:.5f}  val {va:.5f}  ({time.perf_counter() - t0:.0f}s)")
    model.load_state_dict(torch.load(out / "autoencoder.pt", map_location=DEVICE))
    model.eval()

    plt.figure(figsize=(6, 4))
    plt.plot(hist["train"], label="train")
    plt.plot(hist["val"], label="validation (held-out good)")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.legend()
    plt.title("Autoencoder training")
    plt.tight_layout()
    plt.savefig(out / "loss_curve.png", dpi=150)

    # ---- evaluate exactly like Step 1 ----
    scores, labels, maps, masks, shown = [], [], [], [], {}
    for p, dtype, mpath in test:
        rgb = load_image(p)[0]
        emap, rec = error_map(model, rgb, args.size)
        mask = load_mask(mpath)
        scores.append(float(emap.max()))
        labels.append(int(dtype != "good"))
        maps.append(emap)
        masks.append(mask)
        if shown.get(dtype, 0) < args.viz:
            shown[dtype] = shown.get(dtype, 0) + 1
            heat = cv2.applyColorMap(np.clip(emap / (np.percentile(emap, 99.9) + 1e-8) * 255, 0, 255)
                                     .astype(np.uint8), cv2.COLORMAP_JET)
            rec_big = cv2.resize(rec, (CROP, CROP))
            gt = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(gt, cnts, -1, (0, 255, 0), 1)
            panel = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               cv2.cvtColor(rec_big, cv2.COLOR_RGB2BGR), heat, gt])
            cv2.putText(panel, f"{dtype} score={scores[-1]:.3f}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            cv2.imwrite(str(out / "recon" / f"{dtype}_{p.stem}.png"), panel)

    img_auroc = roc_auc_score(labels, scores)
    pix_auroc = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                              np.concatenate([a.ravel() for a in maps]))
    report = (f"category      {args.category}\n"
              f"model         conv autoencoder, {n_params / 1e6:.2f} M params, "
              f"{args.size}px, latent {args.latent}, {args.epochs} epochs\n"
              f"image AUROC   {img_auroc:.4f}\n"
              f"pixel AUROC   {pix_auroc:.4f}\n"
              f"best val MSE  {best:.5f}\n"
              f"train time    {time.perf_counter() - t0:.0f}s on {DEVICE}\n"
              f"\nCompare with results/{args.category}/metrics.txt (PatchCore, Step 1)\n")
    print("\n" + report)
    (out / "metrics.txt").write_text(report)


if __name__ == "__main__":
    main()