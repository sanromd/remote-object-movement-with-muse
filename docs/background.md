# Background: why illumination looks like motion

Origin: Damian's field observation (2026-12-29) tracking slow movement of
quasi-static objects in remote fields — e.g. whether a vertical structure
moved up or down — where even in static conditions the sun's natural
movement caused spurious optical-flow readings. Classic edge detection had
the same problem. The question that started this repo: can we build a 3D
surrogate of a static object under different illumination, and use the data
to train and test vision models?

## Brightness constancy and its violation

Optical flow assumes brightness is preserved as a point moves:
`dL/dt = -v · ∇L`. In reality

```
dL/dt = -v · ∇L + ∂L/∂t|illumination
```

and the second term is routinely the larger one for quasi-static
monitoring. As the sun moves:

- shadow boundaries sweep across the structure;
- the brightness gradient along its height changes with shading;
- highlights and shaded regions migrate across the surface;
- background illumination behind the silhouette changes.

The estimator precisely measures motion of the *brightness pattern*, which
is not attached to the structure. "Subpixel precision" is therefore
misleading: precision about the wrong quantity. Averaging doesn't cancel
the artifact (it is spatially coherent), and timescale separation fails
(structural motion and solar motion are both slow).

Edge detection fails identically: changing sunlight alters gradient
magnitude and distribution, shadow/shading boundaries move across a
stationary structure, and a real geometric edge shifts its apparent
subpixel location as contrast on either side changes. Flow and edges can
agree with each other and both be wrong, because both read the same
illumination-driven intensity field.

## Do event (neuromorphic) cameras help?

A dynamic vision sensor (DVS) pixel has a continuous-time logarithmic
photoreceptor and emits an event `(x, y, timestamp, polarity)` when
log-intensity changes past a threshold (~10–20% relative change). No
frames, no exposure window, microsecond timestamps, ~120 dB dynamic range,
milliwatt sensor power. The original 2008 device already showed 120 dB,
15 µs minimum latency, 23 mW (Lichtsteiner, Posch & Delbruck, IEEE JSSC
2008).

But the measurement is the same temporal derivative, so the ambiguity is
the same: an illumination ramp over a textured static scene produces
events indistinguishable from motion. Specific exposures:

- **Flicker** — mains lighting, LED PWM, screens flood the sensor
  (on-chip anti-flicker filters exist for this reason).
- **Global illumination change** — sunrise, headlights, lightning produce
  same-polarity bursts everywhere there is gradient; contrast-maximization
  or normal-flow estimators will fit a phantom velocity.
- **Shadows/reflections** — a moving shadow edge is a genuine brightness
  edge and generates a valid event stream tracking the shadow.
- **Static-scene blindness** — no change, no events; absolute intensity is
  lost. Fixes: hybrid frame+event pixels (DAVIS), visible/IR fusion,
  micro-saccades (deliberate small sensor motion so static edges keep
  firing).

Advantages over frames: no auto-exposure/gain steps violating constancy,
log response makes uniform multiplicative illumination change a single
synchronized burst then silence, and slow drift below threshold produces
nothing. So: robust to gradual lighting change and self-inflicted gain
changes, exposed to fast illumination dynamics. For quasi-static
structural monitoring a slow brightness change eventually crosses threshold
and fires — the sensor still cannot tell whether the edge moved or the
illumination pattern moved across a stationary edge.

## Mitigations worth benchmarking

- Track silhouette/geometric corners rather than surface shading.
- High-contrast fiducial markers with illumination-stable centroids.
- Displacement relative to nearby stationary references in the same image.
- Reference-frame (long-baseline) comparison instead of integrating
  frame-to-frame steps — far more robust in both prototypes here, but
  watch aliasing onto periodic features.
- Model/regress out sun angle (relationship may be nonlinear).
- Controlled illumination, polarization, or a wavelength with stable
  marker/background contrast.
- Corroborate critical displacement with a geometry-measuring sensor:
  lidar, radar, GNSS, displacement transducer.
- Paired counterfactual training: same pose under different illumination
  penalized for any predicted motion; known displacements under matched
  illumination required to be recovered. This directly teaches
  "brightness-pattern movement is not necessarily object movement".
  Main risk is sim-to-real transfer — geometry, BRDF/materials, sky
  radiance, shadows and camera response must be realistic enough that the
  model doesn't learn invariance only to the simulator's lighting.
