# Illumination surrogate — Blender prototype (2026-12-29)

Follow-up to the analytic toy in `../toy/`
(Lucas–Kanade accumulated +1.22 px spurious vertical motion from a sweeping
shadow edge on a static structure). This is the real Blender version Damian
approved: a 3D scene rendered under counterfactual illumination/motion
combinations, with exact ground truth, used to test vision estimators.

**Headline:** with fixed light all three estimators recover true vertical
displacement to ~0.05–0.08 px MAE. With the structure completely static and
only the sun moving, frame-to-frame accumulation invents **0.8–1.5 px** of
vertical motion (estimator-dependent) — larger than the subpixel structural
signals such monitoring usually targets. Long-baseline comparison against a
reference frame is far less affected (≤0.24 px), except Lucas–Kanade, which
can fail outright by aliasing onto the periodic ladder rungs.

## Scene (`blender_scene.py`)

- Vertical tower/mast (6 m cylinder, collars, crossarm + sensor boxes,
  ladder with rungs, white marker band) with procedural noise/band albedo,
  roughness and bump — painted-metal/concrete-like, no image textures.
- Neighbouring panel + mast to the left that cast a shadow boundary across
  the tower as the sun moves; sandy ground with rocks, distant blocks,
  fence posts; Nishita sky + sun light; fixed camera (50 mm, 640×480).
- Sun azimuth 0 = side light from image-left; positive rotates the sun
  toward the camera. Elevation swept separately.
- Displacement is applied to the structure rig in Z; px↔m is calibrated
  from the actual camera projection at tower depth: **61.32 px/m**
  (so 0.25 px ≈ 4 mm at this geometry). Positive displacement = up
  (image v decreases).
- Rendered here with Blender 4.2.0, Cycles CPU, 16 samples + denoising,
  43 frames in ~8 min on this VM. `dataset/scene.blend` is saved.

## Dataset (`dataset/`, manifest.json + manifest.csv)

| Condition | Frames | Sun | True displacement |
|---|---:|---|---|
| `static_changing_azimuth` | 17 | azimuth −40°…+40° (5° steps), elev 35° | 0 |
| `static_changing_elevation` | 9 | azimuth 0, elev 15°…55° | 0 |
| `moving_fixed_light` | 10 | azimuth 0, elev 35° | −2, −1, −0.5, −0.25, 0, +0.25, +0.5, +1, +2, +3 px up |
| `moving_changing_light` | 7 | azimuth −30°…+30° | ramp 0 → +1.5 px up |

Manifest records per frame: condition, file, sun azimuth/elevation,
displacement in px and metres, and true image-v. `contact-sheet.png`
shows the azimuth sweep and displacement examples.

## Evaluation (`evaluate.py`, results in `results/`)

Estimators on an inner tower ROI (central strip; the full bounding box
includes static sky/walls/ground, which dilutes every estimator toward
zero — a lesson in itself):

- `lk_grid` — goodFeaturesToTrack + pyramidal Lucas–Kanade, median flow
- `phase_corr` — `cv2.phaseCorrelate` with Hann window (subpixel)
- `canny_profile` — Canny edges → horizontal-edge row profile,
  cross-correlation with parabolic subpixel peak

Vertical displacement v (px, image coordinates, + = down), first→last:

| Condition | True dv | Estimator | Frame-to-frame accumulated | Long-baseline |
|---|---:|---|---:|---:|
| static, azimuth sweep | 0 | lk_grid | **−0.81** | +0.24 |
| | | phase_corr | **−1.49** | +0.17 |
| | | canny_profile | −0.19 | −0.05 |
| static, elevation sweep | 0 | lk_grid | +0.28 | +0.16 |
| | | phase_corr | **+1.35** | +0.17 |
| | | canny_profile | +0.07 | −0.02 |
| moving, fixed light | −5.00 | lk_grid | −5.16 | −5.19 |
| | | phase_corr | −4.75 | −5.18 |
| | | canny_profile | −4.72 | −5.07 |
| moving + azimuth sweep | −1.50 | lk_grid | −1.93 | −4.75 (aliasing failure) |
| | | phase_corr | −1.57 | −1.54 |
| | | canny_profile | −1.05 | −1.55 |

Fixed-light recovery vs first frame: MAE 0.076 px (LK), 0.052 px
(phase), 0.056 px (Canny) over −5…0 px — the estimators and the ground
truth calibration are sound when illumination is held constant. The
spurious signal appears only when illumination changes, and mainly when
small frame-to-frame steps are **integrated** — exactly the field
observation. LK also accumulates +1.02 px spurious horizontal motion over
the azimuth sweep.

## Caveats

- One scene, one material set, procedural BRDF (no measured reflectance),
  Nishita sky (no clouds/haze/dust variation), no camera noise, exposure
  changes, compression, vibration, or lens distortion. Denoising at
  16 samples may add small frame-to-frame texture variation.
- The shadow geometry (panel left of tower, side light) is one
  configuration; magnitudes will differ with structure, surroundings,
  sun path and camera placement. Treat numbers as mechanism
  demonstration, not field prediction — same status as the toy, now with
  real 3D shading/shadows.
- Sim-to-real: training an illumination-invariant model on this alone
  would overfit to the simulator's lighting/materials. It is a benchmark
  and augmentation source, not yet a training set.

## Reproduce / extend

```sh
# render (any Blender >= 3.6; on Damian's 4090 laptop Cycles GPU or
# --engine EEVEE will be far faster than this VM's CPU)
blender -b --python blender_scene.py -- --out dataset --samples 16
# evaluate (needs opencv-python-headless, numpy, pillow)
python3 evaluate.py
python3 make_contact_sheet.py
```

On this VM Blender 4.2.0 was downloaded to `~/workspace/.tools/`
(no system Blender, no `bpy` wheel for Python 3.12).

Next steps if wanted: RAFT/learned flow on the same manifest; event-camera
simulation (v2e/ESIM-style) from denser sun sweeps; cloud/haze and
exposure variation; camera vibration; multiple structures/materials and
sun paths for a proper training set with paired counterfactual supervision
(same pose/different light ⇒ zero motion; known motion/same light ⇒
recover it).
