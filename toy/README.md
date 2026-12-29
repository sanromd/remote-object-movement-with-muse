# Illumination surrogate — toy prototype (2026-12-29)

Question (Damian, 2026-12-29): can a 3D surrogate of a static object under
changing illumination generate data to train/test vision models, given that
sun movement caused spurious optical-flow readings on quasi-static vertical
structures in remote fields?

This is a first analytic toy, not Blender: a textured cylindrical vertical
structure, Lambertian shading from a sweeping sun azimuth, and a hard shadow
boundary that sweeps across the structure as azimuth changes. Ground-truth
displacement is known exactly. Motion is estimated with global Lucas–Kanade
over a region of interest on the structure. Run `surrogate.py` to reproduce;
`sun-sweep-strip.png` shows azimuth −30° / 0° / +30°.

## Results (pixels, vertical component v)

- Static structure, frame-to-frame tracking accumulated over sun azimuth
  −30° → +35° (5° steps): **v = +1.22 px spurious**, u ≈ 0. True motion: 0.
- Static, single long-baseline comparison −30° → +30°: v = +0.10 px.
  Frame-to-frame accumulation is what integrates the shadow edge's motion
  into a large false displacement.
- True +0.5 px motion, fixed illumination: recovered v = +0.64 px.
  So the accumulated illumination artifact (1.22 px) is ~2× a real
  half-pixel displacement signal.
- True +0.5 px plus sun sweep −10° → +10°: v = +0.71 px.
- Static, shading change only (shadow removed): v ≈ 0.00 px.
  The moving shadow boundary, not smooth shading, is the culprit here.

## Caveats

Toy geometry/materials, one estimator (global LK), hard shadow edge, no
camera noise/exposure/compression, no clouds or diffuse-sky variation.
Next step if wanted: Blender scene with realistic BRDF, sky model, camera
model, and the counterfactual dataset (static/changing light,
moving/fixed light, moving/changing light) plus edge, feature, RAFT and
event-camera estimators.
