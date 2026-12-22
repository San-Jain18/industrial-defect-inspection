"""
Project 2 - Step 2: Turning scores into PASS / FAIL like a real inspection line
------------------------------------------------------------------------------
AUROC says "defects usually score higher than good parts". A factory needs
one number: score > threshold => REJECT. Choosing it is a business trade-off:

  * Missed defect (escape)  -> bad part reaches the customer   (very costly)
  * False alarm (overkill)  -> good part rejected / re-checked (costs money/time)

The honest way to choose it: use ONLY good images that the model never saw
(a calibration set). In production you have plenty of good parts, but you
can't wait for every kind of defect to appear first.

What this script does:
  1. Split train/good -> 80% memory bank, 20% held-out "calibration" good images
  2. Score the calibration images -> distribution of NORMAL scores
  3. Threshold = a percentile of that distribution (= target false-alarm rate)
  4. Apply to the test set and report:
       - defect catch rate (recall) overall and PER DEFECT TYPE
       - false alarm rate on good test parts
       - comparison with an "oracle" threshold picked on the test set (cheating,
         shown only to see how close the honest method gets)
  5. Plots: score histogram with thresholds, and the trade-off curve

Run:
  python step2_threshold.py --data /path/to/mvtec_anomaly_detection --category bottle
  python step2_threshold.py ... --target-far 0.01     # allow ~1% false alarms
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve
from tqdm import tqdm

from step1_patchcore import (DEVICE, PatchFeatures, anomaly_map, extract,
                             greedy_coreset, list_mvtec, load_image)


def score_images(model, bank, paths):
    scores = []
    for p in tqdm(paths, desc="scoring"):
        x = load_image(p)[1][None].to(DEVICE)
        scores.append(float(anomaly_map(model(x)[0].cpu(), bank).max()))
    return np.array(scores)


def rates(scores, labels, thr):
    pred = scores >= thr          # same convention as sklearn roc_curve
    good, bad = labels == 0, labels == 1
    recall = pred[bad].mean() if bad.any() else float("nan")       # defects caught
    far = pred[good].mean() if good.any() else float("nan")        # good parts rejected
    return recall, far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--calib-frac", type=float, default=0.2)
    ap.add_argument("--target-far", type=float, default=0.05,
                    help="accepted false-alarm rate on good parts (0.05 = 5%)")
    args = ap.parse_args()

    out = Path("results") / args.category
    out.mkdir(parents=True, exist_ok=True)
    train, test = list_mvtec(args.data, args.category)

    # 1) split good training images
    random.Random(0).shuffle(train)
    n_cal = max(5, int(len(train) * args.calib_frac))
    calib, bank_imgs = train[:n_cal], train[n_cal:]
    print(f"{len(bank_imgs)} images -> memory bank, {len(calib)} held-out good -> calibration")

    model = PatchFeatures(args.dim).to(DEVICE)
    feats = extract(model, bank_imgs).reshape(-1, args.dim)
    bank = greedy_coreset(feats, args.coreset).to(DEVICE)

    # 2) normal-score distribution on calibration images
    cal_scores = score_images(model, bank, calib)

    # 3) honest threshold from good images only
    thr = float(np.quantile(cal_scores, 1 - args.target_far)) + 1e-6
    thr_max = float(cal_scores.max()) + 1e-6           # "zero false alarms on calibration"

    # 4) test set
    test_paths = [p for p, _, _ in test]
    types = np.array([t for _, t, _ in test])
    labels = (types != "good").astype(int)
    test_scores = score_images(model, bank, test_paths)

    fpr, tpr, thrs = roc_curve(labels, test_scores)
    oracle = float(thrs[np.argmax(tpr - fpr)])    # best on the test set (cheating!)

    lines = [f"category {args.category}   target false-alarm rate {args.target_far:.0%}\n",
             f"{'threshold':<28}{'value':>8}{'defects caught':>16}{'false alarms':>14}"]
    for name, t in [(f"calibrated ({1 - args.target_far:.0%} pct)", thr),
                    ("calibrated (max of good)", thr_max),
                    ("oracle (uses test labels)", oracle)]:
        r, f = rates(test_scores, labels, t)
        lines.append(f"{name:<28}{t:>8.2f}{r:>15.1%}{f:>14.1%}")

    lines.append(f"\nPer defect type @ calibrated threshold {thr:.2f}:")
    for t in sorted(set(types)):
        m = types == t
        caught = (test_scores[m] >= thr).mean()
        what = "rejected (false alarm)" if t == "good" else "caught"
        lines.append(f"  {t:<20} n={m.sum():<4} {caught:>6.1%} {what}")
    report = "\n".join(lines)
    print("\n" + report)
    (out / "threshold_report.txt").write_text(report + "\n")

    # 5) plots
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(min(test_scores.min(), cal_scores.min()), test_scores.max(), 40)
    ax[0].hist(test_scores[labels == 0], bins, alpha=0.6, label="good (test)")
    ax[0].hist(test_scores[labels == 1], bins, alpha=0.6, label="defect (test)")
    ax[0].hist(cal_scores, bins, histtype="step", lw=2, color="k", label="good (calibration)")
    ax[0].axvline(thr, color="g", ls="--", label=f"calibrated thr {thr:.2f}")
    ax[0].axvline(oracle, color="r", ls=":", label=f"oracle thr {oracle:.2f}")
    ax[0].set(xlabel="image anomaly score", ylabel="count", title="Score distributions")
    ax[0].legend(fontsize=8)

    sweep = np.linspace(test_scores.min(), test_scores.max(), 200)
    rr = np.array([rates(test_scores, labels, t) for t in sweep])
    ax[1].plot(sweep, rr[:, 0], label="defects caught (recall)")
    ax[1].plot(sweep, rr[:, 1], label="false alarm rate")
    ax[1].axvline(thr, color="g", ls="--")
    ax[1].set(xlabel="threshold", ylabel="rate", title="The trade-off you are choosing")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "threshold_analysis.png", dpi=150)
    print(f"\nSaved {out / 'threshold_report.txt'} and {out / 'threshold_analysis.png'}")


if __name__ == "__main__":
    main()