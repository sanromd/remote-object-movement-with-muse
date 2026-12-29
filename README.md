# Remote object movement — illumination surrogate

Can a camera be trusted to measure the slow movement of a quasi-static
structure in a remote field — for example, whether a vertical structure has
moved up or down by a few millimetres — when the sun is moving too?

Field experience says: not naively. Even with the structure completely
static, the natural movement of the sun changes illumination, shading and
shadow boundaries across the structure, and both optical flow and classic
edge detection report spurious movement. This repository builds 3D/analytic
surrogates of that situation, with exact ground truth, to quantify the
artifact and to generate counterfactual data for testing (and eventually
training) vision models that can tell **geometric motion** apart from
**illumination-pattern motion**.

## The problem: brightness constancy

Optical flow rests on the constant-illumination (brightness-constancy)
assumption. The temporal brightness derivative decomposes as

```
dL/dt = -v · ∇L + ∂L/∂t|illumination
```

The first term is the signal: an edge with spatial gradient ∇L moving at
velocity v. The second term is everything else — sweeping shadows, changing
shading, specular glints, clouds. An estimator cannot distinguish them from
brightness alone, so a migrating shadow boundary is tracked as if it were a
migrating material point. Because the illumination change is spatially
coherent, averaging over many pixels does not cancel it, and because both
structural motion and solar motion are slow, frequency filtering does not
separate them either. Edge detectors have the same failure: they faithfully
track the *photometric* edge, which need not be attached to the structure.

Neuromorphic (event) cameras do not escape this. A dynamic-vision-sensor
pixel fires when log-intensity changes past a threshold, which is the same
measurement with the same ambiguity — "brightness change means edge motion"
replaces "brightness is preserved between frames". They are robust to slow
drift and gain/exposure steps, but fully exposed to fast illumination
dynamics (flicker, sweeping shadows). See
[docs/background.md](docs/background.md).

## Approach: counterfactual surrogates

Render the same structure under matched conditions where only one factor
changes, with ground truth known exactly:

- **Static structure, changing illumination** → true displacement 0; any
  measured motion is spurious.
- **Moving structure, fixed illumination** → measures genuine tracking
  sensitivity and calibration.
- **Moving structure, changing illumination** → tests recovery of a known
  displacement under realistic confounding.

Two prototypes so far:

| | [`toy/`](toy/) | [`blender/`](blender/) |
|---|---|---|
| Model | Analytic textured cylinder, Lambertian shading, hard sweeping shadow edge | Blender 3D scene: textured tower, neighbouring panel/mast casting a sweeping shadow, Nishita sky, fixed camera |
| Estimators | Global Lucas–Kanade | Lucas–Kanade grid, phase correlation, Canny edge profile |
| Data | Generated in-script | 43 rendered frames, 4 conditions, manifest with per-frame sun angles + displacement ground truth |

## Headline results

Vertical displacement v in pixels (+ = down). Full tables in
[toy/README.md](toy/README.md) and [blender/README.md](blender/README.md).

**Toy (analytic):** frame-to-frame Lucas–Kanade over sun azimuth
−30° → +35° on a completely static structure accumulates **+1.22 px** of
spurious vertical motion — about twice a real +0.5 px displacement, which
is recovered as +0.64 px under fixed light. A single long-baseline
comparison shows only +0.10 px: it is the frame-to-frame integration of the
moving shadow edge that does the damage. Smooth shading alone (shadow
removed) gives ≈ 0.00 px.

**Blender (real 3D shading/shadows):**

| Condition | True dv | LK accumulated | Phase corr accumulated | Canny accumulated | Long-baseline |
|---|---:|---:|---:|---:|---:|
| Static, azimuth −40°→+40° | 0 | **−0.81** | **−1.49** | −0.19 | ≤ 0.24 |
| Static, elevation 15°→55° | 0 | +0.28 | **+1.35** | +0.07 | ≤ 0.17 |
| Moving, fixed light | −5.00 | −5.16 | −4.75 | −4.72 | ≈ −5.1 |
| Moving + azimuth sweep | −1.50 | −1.93 | −1.57 | −1.05 | LK fails (−4.75, aliasing) |

With fixed light all estimators recover true displacement to
~0.05–0.08 px MAE — calibration is sound (61.32 px/m at tower depth, from
the real camera projection). The spurious ~1 px-scale signal appears only
when illumination changes, and mainly when small frame-to-frame steps are
integrated — exactly the field observation. Reference-frame (long-baseline)
comparison is far more robust, with its own failure mode: Lucas–Kanade can
alias onto periodic features (ladder rungs).

Treat magnitudes as mechanism demonstration, not field prediction: one
scene/material set, procedural BRDF, no clouds, camera noise, exposure
change or vibration yet.

## Repository layout

```
toy/        analytic prototype: surrogate.py, README, sun-sweep strip image
blender/    Blender scene generator, evaluation, dataset + manifest, results
docs/       background notes (brightness constancy, event cameras, mitigations)
```

Note on dataset binaries: the rendered frames (`blender/dataset/*.png`,
~18 MB total), `scene.blend` and the contact-sheet/strip images are
generated artifacts. They are fully reproducible from
`blender/blender_scene.py` (and `toy/surrogate.py`); the manifest
(`blender/dataset/manifest.json` / `.csv`) recording every frame's sun
angles and ground-truth displacement is versioned here. If the PNGs are not
present in your checkout, re-render them with the command below.

## Reproduce

```sh
# toy (numpy; prints results JSON, writes sun-sweep-strip.png)
cd toy && python3 surrogate.py

# blender dataset (any Blender >= 3.6; Cycles GPU or EEVEE much faster
# than CPU — original render: Blender 4.2.0, Cycles CPU, 16 samples,
# 640x480, 43 frames in ~8 min)
cd blender
blender -b --python blender_scene.py -- --out dataset --samples 16

# evaluate (opencv-python-headless, numpy, pillow)
python3 evaluate.py
python3 make_contact_sheet.py
```

## Roadmap

- Learned flow (RAFT and successors) on the same manifest.
- Event-camera simulation (v2e/ESIM-style) from denser sun sweeps; test
  event-based trackers against the same ground truth, including flicker and
  shadow-sweep confounds.
- Cloud/haze/dust variation, exposure/gain changes, compression, camera
  vibration and lens distortion.
- Multiple structures, materials, surroundings and sun paths → a proper
  multi-scene counterfactual training set with paired supervision
  (same pose / different light ⇒ zero motion; known motion / same light ⇒
  recover it) for illumination-invariant models.
- Mitigation benchmarks: silhouette/geometric-corner tracking, fiducial
  markers, reference-frame and relative-to-static-reference measurement,
  sun-angle regression, fusion with geometry-measuring sensors
  (lidar/radar/GNSS).

## License

Public domain (Unlicense) — see [LICENSE](LICENSE).
