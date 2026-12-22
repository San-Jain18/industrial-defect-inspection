"""
Project 2 - Step 3: From heatmap to MEASURED defects (classical CV + deep learning)
---------------------------------------------------------------------------------
An inspection engineer doesn't want "score = 3.7". They want:
    "2 defects: crack 41 px long at top-left, contamination 120 px^2 at centre"

This step is mostly CLASSICAL image processing:

  A. Classical detector: "statistical golden template"
     1. Pick a reference (golden) good image
     2. ALIGN every image to it  (ORB features + RANSAC, fallback ECC)
     3. Flat-field correction    (divide by a heavy blur -> removes uneven lighting)
     4. Build per-pixel MEAN and STD from many aligned good images
     5. Defect map = |test - mean| / std   (z-score: "how unusual is this pixel")

  B. Deep detector: PatchCore heatmap from Step 1

  Two-stage decision (like real inspection lines):
     Stage 1  image-level: PatchCore image score vs. a threshold from held-out
              GOOD images (Step 2). Parts below it PASS and are not segmented.
     Stage 2  pixel-level: only for rejected parts, find and measure defects.
     (use --no-gate to see what happens without stage 1)

  For BOTH maps, the same post-processing:
     6. Threshold (calibrated on held-out GOOD images only)
     7. Morphology: opening removes specks, closing fills holes
     8. Connected components -> one blob per defect
     9. Measure each blob: area, bounding box, length/width/angle (minAreaRect),
        centroid, location on the part, peak score
    10. Evaluate against ground-truth masks: pixel IoU + region-level hit rate

Run:
  python step3_defect_measurement.py --data /path/to/mvtec_anomaly_detection --category bottle
  # optional: real-world units if you know the camera scale
  python step3_defect_measurement.py ... --mm-per-px 0.05

Outputs (results/<category>/step3/):
  defects.csv        one row per detected defect (both methods)
  summary.txt        classical vs PatchCore comparison
  annotated/*.png    input | classical result | PatchCore result | ground truth
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from step1_patchcore import (CROP, DEVICE, RESIZE, PatchFeatures, anomaly_map,
                             extract, greedy_coreset, list_mvtec, load_image, load_mask)


# ============================================================ alignment ====
ORB = cv2.ORB_create(nfeatures=1500)
MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def align(gray, ref_gray):
    """Return 2x3 affine matrix mapping `gray` onto `ref_gray`, plus method used."""
    k1, d1 = ORB.detectAndCompute(gray, None)
    k2, d2 = ORB.detectAndCompute(ref_gray, None)
    if d1 is not None and d2 is not None and len(k1) > 20 and len(k2) > 20:
        matches = sorted(MATCHER.match(d1, d2), key=lambda m: m.distance)[:300]
        if len(matches) >= 15:
            src = np.float32([k1[m.queryIdx].pt for m in matches])
            dst = np.float32([k2[m.trainIdx].pt for m in matches])
            M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.0)
            if M is not None and inliers is not None and inliers.sum() >= 12:
                return M, "orb"
    # fallback: intensity-based ECC (works on smooth parts with few corners)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        _, M = cv2.findTransformECC(ref_gray.astype(np.float32), gray.astype(np.float32),
                                    M, cv2.MOTION_EUCLIDEAN, crit, None, 5)
        return cv2.invertAffineTransform(M), "ecc"
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32), "none"


def warp(img, M):
    return cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


# ======================================================= classical model ===
def flat_field(gray):
    """Remove slow lighting variation: image / estimated illumination.
    A large MEDIAN blur estimates the lighting while ignoring small defects
    (a Gaussian blur would smear a bright scratch into a big halo)."""
    light = cv2.GaussianBlur(cv2.medianBlur(gray, 41).astype(np.float32), (0, 0), 5)
    return (gray.astype(np.float32) + 1.0) / (light + 1.0)


def prep(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


class GoldenTemplate:
    def __init__(self, ref_rgb, good_rgbs):
        self.ref = prep(ref_rgb)
        stack = [flat_field(warp(prep(r), align(prep(r), self.ref)[0])) for r in
                 tqdm(good_rgbs, desc="golden template")]
        stack = np.stack(stack)
        self.mean = stack.mean(0)
        self.std = stack.std(0) + 0.02          # floor avoids dividing by ~0
        self.methods = {}

    def defect_map(self, rgb):
        g = prep(rgb)
        M, method = align(g, self.ref)
        self.methods[method] = self.methods.get(method, 0) + 1
        z = np.abs(flat_field(warp(g, M)) - self.mean) / self.std
        z = cv2.GaussianBlur(z, (0, 0), 2)
        return warp(z, cv2.invertAffineTransform(M))   # back into the test image's frame


# ========================================================= post-process ====
def to_mask(amap, thr, min_area):
    m = (amap >= thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)     # remove isolated specks
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)    # fill small holes / join pieces
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            m[lab == i] = 0
    return m


def where(cx, cy):
    rows, cols = ["top", "middle", "bottom"], ["left", "centre", "right"]
    r, c = rows[min(int(cy / CROP * 3), 2)], cols[min(int(cx / CROP * 3), 2)]
    return "centre" if (r, c) == ("middle", "centre") else f"{r}-{c}"


def measure(mask, amap, scale):
    """scale = original-image pixels (or mm) per working pixel."""
    out = []
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        blob = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (w, h), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        x, y, bw, bh = stats[i, :4]
        out.append({
            "area": stats[i, cv2.CC_STAT_AREA] * scale ** 2,
            "length": max(w, h) * scale,
            "width": min(w, h) * scale,
            "angle_deg": round(float(ang), 1),
            "bbox": (int(x), int(y), int(bw), int(bh)),
            "centroid": (round(float(cent[i][0]), 1), round(float(cent[i][1]), 1)),
            "location": where(*cent[i]),
            "peak": float(amap[blob > 0].max()),
            "contour": cnts,
        })
    return out


# =========================================================== evaluation ====
def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else inter / union


def region_hits(pred, gt):
    """GT regions touched by a prediction, and predicted blobs touching no GT."""
    ng, gl = cv2.connectedComponents(gt.astype(np.uint8))
    npd, pl = cv2.connectedComponents(pred.astype(np.uint8))
    hit = sum(1 for i in range(1, ng) if pred[gl == i].any())
    false = sum(1 for i in range(1, npd) if not gt[pl == i].any())
    return hit, ng - 1, false


def draw(rgb, defects, title, color):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for i, d in enumerate(defects, 1):
        cv2.drawContours(img, d["contour"], -1, color, 1)
        x, y, w, h = d["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.putText(img, str(i), (x, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1)
    cv2.putText(img, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


# ================================================================= main ====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--pixel-q", type=float, default=0.999,
                    help="pixel threshold = this quantile of scores on held-out good images")
    ap.add_argument("--min-area", type=int, default=20, help="ignore blobs smaller than this (px)")
    ap.add_argument("--mm-per-px", type=float, default=None,
                    help="camera scale in ORIGINAL image pixels; omit to report pixels")
    ap.add_argument("--viz", type=int, default=4)
    ap.add_argument("--no-gate", action="store_true",
                    help="skip stage 1 (segment every image, like the first version)")
    args = ap.parse_args()

    out = Path("results") / args.category / "step3"
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    train, test = list_mvtec(args.data, args.category)
    random.Random(0).shuffle(train)
    n_cal = max(5, int(len(train) * 0.2))
    calib, fit = train[:n_cal], train[n_cal:]

    # working pixel -> original pixel (-> mm)
    orig_w = cv2.imread(str(test[0][0])).shape[1]
    scale = orig_w / RESIZE * (args.mm_per_px or 1.0)
    unit = "mm" if args.mm_per_px else "px"

    # ---- build both models from GOOD images only ----
    golden = GoldenTemplate(load_image(fit[0])[0], [load_image(p)[0] for p in fit[1:61]])
    model = PatchFeatures(args.dim).to(DEVICE)
    bank = greedy_coreset(extract(model, fit).reshape(-1, args.dim), args.coreset).to(DEVICE)

    def deep_map(rgb_tensor):
        return anomaly_map(model(rgb_tensor[None].to(DEVICE))[0].cpu(), bank)

    # ---- calibrate PIXEL thresholds on held-out good images ----
    cal_c, cal_d, cal_img = [], [], []
    for p in tqdm(calib, desc="calibrating"):
        rgb, x = load_image(p)
        cal_c.append(golden.defect_map(rgb).ravel())
        d = deep_map(x)
        cal_d.append(d.ravel())
        cal_img.append(float(d.max()))
    image_thr = max(cal_img) + 1e-6           # stage 1: "max of good" rule from Step 2
    print(f"stage 1 image threshold: {image_thr:.3f}" + ("  (DISABLED)" if args.no_gate else ""))
    thr = {"classical": float(np.quantile(np.concatenate(cal_c), args.pixel_q)),
           "patchcore": float(np.quantile(np.concatenate(cal_d), args.pixel_q))}
    print("pixel thresholds:", {k: round(v, 3) for k, v in thr.items()})

    # ---- inspect test set ----
    stats = {m: {"iou": [], "hit": 0, "gt": 0, "false": 0, "good_flagged": 0, "n_good": 0}
             for m in thr}
    rows, shown = [], {}
    gate = {"good_pass": 0, "good_total": 0, "bad_reject": 0, "bad_total": 0}
    for p, dtype, mpath in tqdm(test, desc="inspecting"):
        rgb, x = load_image(p)
        gt = load_mask(mpath)
        maps = {"classical": golden.defect_map(rgb), "patchcore": deep_map(x)}
        img_score = float(maps["patchcore"].max())
        rejected = args.no_gate or img_score >= image_thr
        if dtype == "good":
            gate["good_total"] += 1
            gate["good_pass"] += int(not rejected)
        else:
            gate["bad_total"] += 1
            gate["bad_reject"] += int(rejected)
        panels = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)]
        cv2.putText(panels[0], f"{'REJECT' if rejected else 'PASS'} {img_score:.2f}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 255) if rejected else (0, 255, 0), 1)
        for method, amap in maps.items():
            if rejected:
                mask = to_mask(amap, thr[method], args.min_area)
            else:
                mask = np.zeros_like(gt)               # passed stage 1: nothing to segment
            defects = measure(mask, amap, scale)
            s = stats[method]
            if dtype == "good":
                s["n_good"] += 1
                s["good_flagged"] += int(len(defects) > 0)
            else:
                s["iou"].append(iou(mask, gt))
                h, g, f = region_hits(mask, gt)
                s["hit"] += h
                s["gt"] += g
                s["false"] += f
            for i, d in enumerate(defects, 1):
                rows.append([args.category, dtype, p.name, method, i, d["location"],
                             round(d["area"], 2), round(d["length"], 2), round(d["width"], 2),
                             d["angle_deg"], *d["bbox"], round(d["peak"], 3)])
            color = (0, 200, 255) if method == "classical" else (255, 0, 255)
            panels.append(draw(rgb, defects, f"{method}: {len(defects)} defect(s)", color))

        if shown.get(dtype, 0) < args.viz:
            shown[dtype] = shown.get(dtype, 0) + 1
            gt_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            cnts, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(gt_img, cnts, -1, (0, 255, 0), 1)
            cv2.putText(gt_img, f"ground truth: {dtype}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            cv2.imwrite(str(out / "annotated" / f"{dtype}_{p.stem}.png"),
                        np.hstack(panels + [gt_img]))

    # ---- write results ----
    with open(out / "defects.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "true_type", "image", "method", "defect_id", "location",
                    f"area_{unit}2", f"length_{unit}", f"width_{unit}", "angle_deg",
                    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "peak_score"])
        w.writerows(rows)

    lines = [f"category {args.category}   pixel threshold quantile {args.pixel_q}",
             f"alignment used (classical): {golden.methods}\n",
             "STAGE 1 (image-level, PatchCore score >= " + f"{image_thr:.3f}" + ")"
             + ("  [disabled with --no-gate]" if args.no_gate else ""),
             f"  defective parts rejected: {gate['bad_reject']}/{gate['bad_total']}",
             f"  good parts passed:        {gate['good_pass']}/{gate['good_total']}\n",
             "STAGE 2 (pixel-level, on rejected parts)",
             f"{'method':<11}{'mean IoU':>9}{'regions found':>15}{'false blobs':>13}{'good parts flagged':>20}"]
    for m, s in stats.items():
        miou = np.mean(s["iou"]) if s["iou"] else float("nan")
        found = f"{s['hit']}/{s['gt']}"
        flagged = f"{s['good_flagged']}/{s['n_good']}"
        lines.append(f"{m:<11}{miou:>9.3f}{found:>15}{s['false']:>13}{flagged:>20}")
    report = "\n".join(lines)
    print("\n" + report)
    (out / "summary.txt").write_text(report + "\n")
    print(f"\nSaved {out / 'defects.csv'}, summary.txt and annotated/")


if __name__ == "__main__":
    main()