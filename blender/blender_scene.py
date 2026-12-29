#!/usr/bin/env python3
"""
Blender counterfactual illumination-surrogate dataset.

Run headless:
  blender -b --python blender_scene.py -- --out dataset --samples 16
Or with the bpy module:
  python -c "import runpy,sys; sys.argv=['blender_scene.py','--','--out','dataset']; runpy.run_path('blender_scene.py')"

Scene: a textured vertical tower/mast in an open field, a neighbouring
panel/mast that casts a shadow boundary across the tower as the sun sweeps,
Nishita sky + sun light, fixed camera. Ground truth (sun azimuth/elevation,
vertical displacement in px and metres) is written to manifest.json/.csv.

Conditions
  A  static_changing_azimuth    disp = 0, azimuth -40..+40 deg (5 deg steps)
  A2 static_changing_elevation  disp = 0, azimuth 0, elevation 15..55 deg
  B  moving_fixed_light         azimuth 0, elevation 35,
                                disp = -2..+3 px (subpixel to few px)
  C  moving_changing_light      azimuth -30..+30, disp ramp 0 -> +1.5 px
Displacement sign: positive = structure moves UP in the image
(image v decreases). 1 px is calibrated at the tower depth from the
actual camera projection and recorded in the manifest.
"""
import argparse, csv, json, math, os, random, sys

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ---------------------------------------------------------------- args
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"))
p.add_argument("--samples", type=int, default=16, help="Cycles samples (CPU)")
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
p.add_argument("--quick", action="store_true", help="tiny subset for smoke test")
args = p.parse_args(argv)
OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
random.seed(7)

# ---------------------------------------------------------------- reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ---------------------------------------------------------------- materials
def principled(mat):
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

def set_in(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return

def noise_material(name, col_a, col_b, roughness=0.85, metallic=0.0,
                   noise_scale=4.0, bump=0.15, bands=0):
    """Procedural albedo: noise mottling (+ optional horizontal bands)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = principled(mat)
    set_in(bsdf, ["Roughness"], roughness)
    set_in(bsdf, ["Metallic"], metallic)
    tex = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1, 1, 1)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.7
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*col_a, 1)
    ramp.color_ramp.elements[1].position = 0.65
    ramp.color_ramp.elements[1].color = (*col_b, 1)
    nt.links.new(tex.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    color_out = ramp.outputs["Color"]
    if bands:
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"
        try:
            wave.bands_direction = "Z"
        except Exception:
            pass
        wave.inputs["Scale"].default_value = bands
        wave.inputs["Distortion"].default_value = 0.0
        wave.inputs["Detail"].default_value = 0.0
        wramp = nt.nodes.new("ShaderNodeValToRGB")
        wramp.color_ramp.elements[0].position = 0.45
        wramp.color_ramp.elements[0].color = (0.78, 0.78, 0.78, 1)
        wramp.color_ramp.elements[1].position = 0.55
        wramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1)
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = 1.0
        nt.links.new(tex.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Fac"], wramp.inputs["Fac"])
        nt.links.new(color_out, mix.inputs[1])
        nt.links.new(wramp.outputs["Color"], mix.inputs[2])
        color_out = mix.outputs["Color"]
    nt.links.new(color_out, bsdf.inputs["Base Color"])
    if bump:
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = bump
        bmp.inputs["Distance"].default_value = 0.05
        nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

MAT_TOWER = noise_material("tower_painted_metal_concrete",
                           (0.10, 0.11, 0.12), (0.30, 0.29, 0.26),
                           roughness=0.75, metallic=0.15, noise_scale=3.0,
                           bump=0.2, bands=7)
MAT_DARK = noise_material("dark_metal", (0.08, 0.09, 0.10), (0.22, 0.23, 0.24),
                          roughness=0.55, metallic=0.6, noise_scale=6.0)
MAT_RUST = noise_material("rust", (0.25, 0.12, 0.06), (0.45, 0.25, 0.13),
                          roughness=0.95, noise_scale=8.0, bump=0.3)
MAT_GROUND = noise_material("sandy_ground", (0.16, 0.12, 0.07), (0.32, 0.25, 0.16),
                            roughness=1.0, noise_scale=1.2, bump=0.25)
MAT_PANEL = noise_material("neighbour_panel", (0.12, 0.13, 0.14), (0.24, 0.23, 0.21),
                           roughness=0.8, metallic=0.1, noise_scale=2.0)
MAT_ROCK = noise_material("rock", (0.25, 0.23, 0.21), (0.45, 0.42, 0.38),
                          roughness=1.0, noise_scale=5.0, bump=0.4)

# ---------------------------------------------------------------- geometry
def add_cube(name, loc, scale, mat, parent=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    if parent:
        o.parent = parent
    return o

def add_cyl(name, loc, radius, depth, mat, parent=None, verts=48):
    bpy.ops.mesh.primitive_cylinder_add(location=loc, radius=radius, depth=depth,
                                        vertices=verts)
    o = bpy.context.active_object
    o.name = name
    if mat:
        o.data.materials.append(mat)
    if parent:
        o.parent = parent
    return o

# ground + distant context (static)
bpy.ops.mesh.primitive_plane_add(size=90, location=(0, 12, 0))
ground = bpy.context.active_object
ground.name = "ground"
ground.data.materials.append(MAT_GROUND)
for i in range(26):  # scattered rocks
    x, y = random.uniform(-14, 14), random.uniform(-6, 18)
    if abs(x) < 2.2 and abs(y) < 2.2:
        continue
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=random.uniform(0.12, 0.45),
                                          location=(x, y, 0.08))
    r = bpy.context.active_object
    r.name = f"rock_{i}"
    r.scale.z = 0.55
    r.data.materials.append(MAT_ROCK)
for i, (x, y, w, h) in enumerate([(-11, 22, 9, 2.2), (9, 26, 12, 3.0), (0, 34, 20, 4.0)]):
    add_cube(f"distant_block_{i}", (x, y, h / 2), (w, 3, h), MAT_PANEL)
# fence posts receding to the right (background texture / parallax reference)
for i in range(6):
    add_cyl(f"fence_post_{i}", (4.5 + i * 1.6, 2.0 + i * 1.8, 0.55), 0.05, 1.1, MAT_DARK, verts=12)

# shadow-casting neighbour: panel + mast to the left-front of the tower.
# As the sun azimuth sweeps, its shadow boundary sweeps across the tower.
add_cube("neighbour_panel", (-3.2, 0.3, 2.6), (0.18, 3.0, 5.2), MAT_PANEL)
add_cyl("neighbour_mast", (-2.7, -2.4, 3.4), 0.16, 6.8, MAT_DARK)
add_cube("neighbour_crossarm", (-2.7, -2.4, 6.1), (1.8, 0.12, 0.12), MAT_DARK)

# static base platform (tower moves relative to it by <= a few px)
add_cyl("base_platform", (0, 0, 0.14), 1.25, 0.28, MAT_PANEL)

# ---- the structure under test, parented to a rig we displace in Z
rig = bpy.data.objects.new("StructureRig", None)
scene.collection.objects.link(rig)
add_cyl("tower", (0, 0, 3.25), 0.55, 6.0, MAT_TOWER, parent=rig)
for i, z in enumerate((1.6, 3.1, 4.6)):
    add_cyl(f"collar_{i}", (0, 0, z), 0.63, 0.20, MAT_RUST if i == 1 else MAT_DARK, parent=rig)
bpy.ops.mesh.primitive_cone_add(location=(0, 0, 6.45), radius1=0.55, radius2=0.08, depth=0.45, vertices=48)
cap = bpy.context.active_object
cap.name = "tower_cap"
cap.data.materials.append(MAT_DARK)
cap.parent = rig
add_cyl("antenna", (0, 0, 6.95), 0.025, 0.7, MAT_DARK, parent=rig, verts=10)
add_cube("crossarm", (0, 0, 5.35), (2.3, 0.10, 0.10), MAT_DARK, parent=rig)
add_cube("sensor_box_L", (-1.0, 0, 5.05), (0.34, 0.26, 0.5), MAT_RUST, parent=rig)
add_cube("sensor_box_R", (1.0, 0, 5.05), (0.34, 0.26, 0.5), MAT_DARK, parent=rig)
# ladder on the camera-facing side: strong horizontal edges (rungs)
for sx in (-0.26, 0.26):
    add_cube(f"ladder_rail_{sx}", (sx, -0.60, 3.0), (0.05, 0.05, 5.4), MAT_DARK, parent=rig)
for i in range(11):
    add_cube(f"ladder_rung_{i}", (0, -0.60, 0.55 + i * 0.5), (0.52, 0.045, 0.045),
             MAT_DARK, parent=rig)
# painted marker band (high-contrast fiducial-like feature)
add_cyl("marker_band", (0, 0, 2.35), 0.565, 0.30,
        noise_material("marker_white", (0.85, 0.85, 0.83), (0.95, 0.95, 0.93),
                       roughness=0.6, noise_scale=10.0, bump=0.0), parent=rig)

# ---------------------------------------------------------------- camera
cam_data = bpy.data.cameras.new("Camera")
cam = bpy.data.objects.new("Camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -14.5, 3.4)
target = Vector((0.0, 0.0, 3.25))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.lens = 50.0
scene.camera = cam
# resolution must be set BEFORE world_to_camera_view calibration:
# its normalized y depends on the frame aspect ratio.
scene.render.resolution_x = args.width
scene.render.resolution_y = args.height
scene.render.resolution_percentage = 100

# px-per-metre at tower depth, from the real projection
bpy.context.view_layer.update()
p0 = world_to_camera_view(scene, cam, Vector((0, 0, 3.0)))
p1 = world_to_camera_view(scene, cam, Vector((0, 0, 4.0)))
PX_PER_M = abs(p1.y - p0.y) * args.height
# tower ROI in pixels (x0, y0, x1, y1), y down
roi_pts = [world_to_camera_view(scene, cam, Vector(v)) for v in
           ((-0.85, 0, 0.35), (0.85, 0, 0.35), (-0.85, 0, 6.2), (0.85, 0, 6.2))]
ROI = [max(0, int(min(q.x for q in roi_pts) * args.width)),
       max(0, int((1 - max(q.y for q in roi_pts)) * args.height)),
       min(args.width, int(max(q.x for q in roi_pts) * args.width)),
       min(args.height, int((1 - min(q.y for q in roi_pts)) * args.height))]
print(f"PX_PER_M={PX_PER_M:.3f} ROI={ROI}")

# ---------------------------------------------------------------- sun + sky
sun_data = bpy.data.lights.new("Sun", type="SUN")
sun_data.energy = 5.0
sun_data.angle = math.radians(0.7)
sun = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun)

world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
wnt = world.node_tree
bg = next(n for n in wnt.nodes if n.type == "BACKGROUND")
sky = wnt.nodes.new("ShaderNodeTexSky")
try:
    sky.sky_type = "NISHITA"
except Exception:
    pass
sky.sun_disc = True
bg.inputs["Strength"].default_value = 0.22
wnt.links.new(sky.outputs["Color"], bg.inputs["Color"])

def set_sun(azimuth_deg, elevation_deg):
    """Azimuth 0 = sun to image-left (-X, side light); + rotates the sun
    toward the camera (-Y), - toward behind the structure (+Y). Side light
    is what makes the neighbour panel cast a shadow boundary across the
    tower that sweeps as the sun moves."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    sun_pos = Vector((-math.cos(az) * math.cos(el),
                      -math.sin(az) * math.cos(el),
                      math.sin(el)))
    light_dir = -sun_pos
    sun.rotation_euler = light_dir.to_track_quat("-Z", "Y").to_euler()
    # Nishita: sun_rotation measured from +Y axis convention; keep sky and
    # light roughly consistent (exact sky-disc match is not critical here).
    sky.sun_elevation = el
    sky.sun_rotation = math.radians(90.0 + azimuth_deg)

# ---------------------------------------------------------------- render setup
scene.render.resolution_x = args.width
scene.render.resolution_y = args.height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_depth = "8"
if args.engine == "CYCLES":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    try:
        scene.cycles.device = "CPU"
    except Exception:
        pass
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(scene, "eevee") and \
        bpy.app.version >= (4, 2, 0) else "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = 32
        scene.eevee.use_shadow_jitter_viewport = True
    except Exception:
        pass
for vt in ("AgX", "Filmic", "Standard"):
    try:
        scene.view_settings.view_transform = vt
        break
    except Exception:
        continue
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

# ---------------------------------------------------------------- dataset
conditions = []
for az in range(-40, 41, 5):
    conditions.append(("static_changing_azimuth", float(az), 35.0, 0.0))
for el in range(15, 56, 5):
    conditions.append(("static_changing_elevation", 0.0, float(el), 0.0))
for disp in (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
    conditions.append(("moving_fixed_light", 0.0, 35.0, disp))
for i, az in enumerate(range(-30, 31, 10)):
    conditions.append(("moving_changing_light", float(az), 35.0, 0.25 * i))
if args.quick:
    conditions = [c for c in conditions if c[0] == "static_changing_azimuth"][::6] + \
                 [c for c in conditions if c[0] == "moving_fixed_light"][::3]

manifest = []
counters = {}
for cond, az, el, disp_px in conditions:
    idx = counters.get(cond, 0)
    counters[cond] = idx + 1
    set_sun(az, el)
    dz_m = disp_px / PX_PER_M
    rig.location = (0.0, 0.0, dz_m)
    bpy.context.view_layer.update()
    fname = f"{cond}_{idx:03d}_az{az:+05.1f}_el{el:04.1f}_disp{disp_px:+.2f}px.png"
    fpath = os.path.join(OUT, fname)
    scene.render.filepath = fpath
    bpy.ops.render.render(write_still=True)
    manifest.append({
        "condition": cond, "index": idx, "file": fname,
        "sun_azimuth_deg": az, "sun_elevation_deg": el,
        "displacement_px_up": disp_px, "displacement_m_up": round(dz_m, 6),
        "true_image_v_px": -disp_px,  # image coordinates: v down
    })
    print(f"rendered {fname}")

meta = {
    "blender_version": bpy.app.version_string,
    "engine": args.engine, "samples": args.samples,
    "resolution": [args.width, args.height],
    "px_per_m_at_tower": PX_PER_M,
    "tower_roi_px_xyxy": ROI,
    "displacement_sign": "positive displacement_px_up = structure up = image v decreases",
    "sun_azimuth_convention": "0 = image-left (-X) side light, positive rotates sun toward camera (-Y)",
    "frames": manifest,
}
with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(meta, f, indent=1)
with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
    w.writeheader()
    w.writerows(manifest)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "scene.blend"))
print(f"DONE {len(manifest)} frames -> {OUT}")
