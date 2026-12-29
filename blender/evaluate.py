#!/usr/bin/env python3
"""
Evaluate motion estimators on the Blender counterfactual dataset.

Estimators (all on the tower ROI from the manifest):
  lk_grid       goodFeaturesToTrack + pyramidal Lucas-Kanade, median flow
  phase_corr    cv2.phaseCorrelate on the ROI (Hann window), subpixel
  canny_profile Canny edges -> horizontal edge row-profile, cross-correlation
                with parabolic subpixel peak

For each condition we report frame-to-frame accumulated displacement and
long-baseline (first -> last / reference -> each) displacement, in image
coordinates (v positive down), against ground truth.

Usage: python3 evaluate.py [--dataset dataset] [--out results]
"""
import argparse, json, os
import numpy as np
import cv2

p = argparse.ArgumentParser()
base = os.path.dirname(os.path.abspath(__file__))
p.add_argument("--dataset", default=os.path.join(base, "dataset"))
p.add_argument("--out", default=os.path.join(base, "results"))
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

with open(os.path.join(args.dataset, "manifest.json")) as f:
    meta = json.load(f)
bx0, by0, bx1, by1 = meta["tower_roi_px_xyxy"]
# Inner ROI: central strip of the tower only. The full bbox includes static
# sky/walls/ground/platform, which dilutes every estimator toward zero --
# itself a useful lesson, but here we want the structure's apparent motion.
mx, my = int(0.20 * (bx1 - bx0)), int(0.08 * (by1 - by0))
x0, y0, x1, y1 = bx0 + mx, by0 + my, bx1 - mx, by1 - my
print(f"ROI x{x0}:{x1} y{y0}:{y1}  px_per_m={meta['px_per_m_at_tower']:.2f}")

frames = {}
for fr in meta["frames"]:
    img = cv2.imread(os.path.join(args.dataset, fr["file"]), cv2.IMREAD_GRAYSCALE)
    assert img is not None, fr["file"]
    frames.setdefault(fr["condition"], []).append((fr, img[y0:y1, x0:x1].astype(np.float32)))

# ---------------------------------------------------------------- estimators
def lk_grid(a, b):
    a8, b8 = a.astype(np.uint8), b.astype(np.uint8)
    pts = cv2.goodFeaturesToTrack(a8, maxCorners=400, qualityLevel=0.01,
                                  minDistance=6, blockSize=5)
    if pts is None or len(pts) < 10:
        return np.array([np.nan, np.nan]), 0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        a8, b8, pts, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    ok = status.ravel() == 1
    if ok.sum() < 10:
        return np.array([np.nan, np.nan]), int(ok.sum())
    flow = (nxt[ok] - pts[ok]).reshape(-1, 2)
    return np.median(flow, axis=0), int(ok.sum())

_hann = {}
def phase_corr(a, b):
    if a.shape not in _hann:
        _hann[a.shape] = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _resp = cv2.phaseCorrelate(a, b, _hann[a.shape])
    return np.array([dx, dy])

def _row_profile(img):
    edges = cv2.Canny(img.astype(np.uint8), 50, 150)
    # weight horizontal edges: |dI/dy| large; profile = edge count per row
    return (edges > 0).sum(axis=1).astype(np.float64)

def canny_profile(a, b, max_shift=12):
    pa, pb = _row_profile(a), _row_profile(b)
    pa, pb = pa - pa.mean(), pb - pb.mean()
    best = []
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            c = np.dot(pa[:len(pa) - s or None], pb[s:]) if s else np.dot(pa, pb)
        else:
            c = np.dot(pa[-s:], pb[:len(pb) + s])
        best.append((s, c))
    shifts = np.array([s for s, _ in best], float)
    corrs = np.array([c for _, c in best])
    k = int(np.argmax(corrs))
    if 0 < k < len(corrs) - 1:  # parabolic subpixel
        d = 0.5 * (corrs[k - 1] - corrs[k + 1]) / (corrs[k - 1] - 2 * corrs[k] + corrs[k + 1] + 1e-12)
    else:
        d = 0.0
    return np.array([0.0, shifts[k] + d])  # vertical only

ESTIMATORS = {"lk_grid": lambda a, b: lk_grid(a, b)[0],
              "phase_corr": phase_corr,
              "canny_profile": canny_profile}

# ---------------------------------------------------------------- run
results = {}
for cond, items in frames.items():
    items.sort(key=lambda t: t[0]["index"])
    true_v = np.array([fr["true_image_v_px"] for fr, _ in items])
    results[cond] = {"true_v_first_last_px": float(true_v[-1] - true_v[0]),
                     "n_frames": len(items), "estimators": {}}
    for name, fn in ESTIMATORS.items():
        # frame-to-frame accumulation
        steps = [fn(items[i][1], items[i + 1][1]) for i in range(len(items) - 1)]
        accum = np.nansum(np.array(steps), axis=0)
        # long baseline first -> last
        longb = fn(items[0][1], items[-1][1])
        # per-frame vs first frame (for moving_fixed_light recovery curve)
        vs_first = [fn(items[0][1], img) for _, img in items]
        results[cond]["estimators"][name] = {
            "accumulated_uv_px": [round(float(accum[0]), 3), round(float(accum[1]), 3)],
            "long_baseline_uv_px": [round(float(longb[0]), 3), round(float(longb[1]), 3)],
            "vs_first_v_px": [round(float(v[1]), 3) for v in vs_first],
            "true_v_vs_first_px": [round(float(v - true_v[0]), 3) for v in true_v],
        }
    print(f"\n== {cond} (n={len(items)}, true dv first->last "
          f"{results[cond]['true_v_first_last_px']:+.2f} px) ==")
    for name, r in results[cond]["estimators"].items():
        print(f"  {name:14s} accum v={r['accumulated_uv_px'][1]:+.3f}  "
              f"long-base v={r['long_baseline_uv_px'][1]:+.3f}  "
              f"(u accum {r['accumulated_uv_px'][0]:+.3f})")

# moving_fixed_light recovery detail
mf = results.get("moving_fixed_light")
if mf:
    print("\nmoving_fixed_light recovery (v px, vs first frame):")
    print("  true:      ", mf["estimators"]["lk_grid"]["true_v_vs_first_px"])
    for name, r in mf["estimators"].items():
        err = np.array(r["vs_first_v_px"]) - np.array(r["true_v_vs_first_px"])
        print(f"  {name:14s} {r['vs_first_v_px']}  MAE={np.nanmean(np.abs(err)):.3f} px")

with open(os.path.join(args.out, "results.json"), "w") as f:
    json.dump({"roi_px_xyxy": [x0, y0, x1, y1],
               "px_per_m_at_tower": meta["px_per_m_at_tower"],
               "conditions": results}, f, indent=1)

# markdown table
lines = ["| Condition | True dv (px) | Estimator | Accumulated v (px) | Long-baseline v (px) |",
         "|---|---:|---|---:|---:|"]
for cond, r in results.items():
    for name, e in r["estimators"].items():
        lines.append(f"| {cond} | {r['true_v_first_last_px']:+.2f} | {name} | "
                     f"{e['accumulated_uv_px'][1]:+.3f} | {e['long_baseline_uv_px'][1]:+.3f} |")
with open(os.path.join(args.out, "results_table.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
print(f"\nwrote {args.out}/results.json and results_table.md")
