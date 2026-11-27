"""Render a CMU BVH clip onto a simple human mannequin with Blender (headless).

blender -b --factory-startup --python render_bvh.py -- <in.bvh> <out.mp4> [azimuth_deg=90] [body=0] [res=480]

- BVH units (CMU / cgspeed) are ~0.056 m, 120 fps -> rendered at 24 fps (every 5th frame).
- Mannequin = one capsule per bone, skinned with an Armature modifier (shirt / trousers / skin colours).
- Camera is fixed for the whole clip (like a phone on a tripod), placed so the whole motion stays in frame.
- azimuth: 0 = front of the performer's start pose, 90 = side.  body: 0/1/2 = different colours + thickness.
"""
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
BVH, OUT = argv[0], argv[1]
AZ = float(argv[2]) if len(argv) > 2 else 90.0
BODY = int(argv[3]) if len(argv) > 3 else 0
RES = int(argv[4]) if len(argv) > 4 else 480
SCALE, SRC_FPS, FPS = 0.056444, 120, 24

PALETTES = [  # shirt, trousers, skin
    ((0.10, 0.25, 0.55), (0.08, 0.08, 0.09), (0.80, 0.60, 0.48)),
    ((0.70, 0.15, 0.12), (0.20, 0.25, 0.35), (0.55, 0.38, 0.28)),
    ((0.85, 0.85, 0.82), (0.30, 0.22, 0.15), (0.92, 0.75, 0.62)),
]
THICK = [1.0, 1.25, 0.85][BODY % 3]

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_anim.bvh(filepath=BVH, global_scale=SCALE, frame_start=1, use_fps_scale=False,
                        update_scene_duration=True, rotate_mode="NATIVE", axis_forward="-Z", axis_up="Y")
arm = next(o for o in sc.objects if o.type == "ARMATURE")
n_src = int(arm.animation_data.action.frame_range[1])


def mat(name, rgb, rough=0.7):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = rough
    return m


shirt, pants, skin = PALETTES[BODY % 3]
M = {"shirt": mat("shirt", shirt), "pants": mat("pants", pants), "skin": mat("skin", skin)}


def part_of(bone):
    n = bone.lower()
    if "head" in n or "neck" in n:
        return "skin"
    if any(k in n for k in ("hand", "finger", "thumb", "forearm")):
        return "skin"
    if any(k in n for k in ("upleg", "leg", "foot", "toe", "hipjoint")):
        return "pants"
    return "shirt"


def radius_of(bone, length):
    n = bone.lower()
    if "head" in n:
        return 0.11
    if "neck" in n:
        return 0.05
    if "spine" in n or n == "hips":
        return 0.13
    if "upleg" in n:
        return 0.075
    if "leg" in n:
        return 0.055
    if "foot" in n or "toe" in n:
        return 0.04
    if "shoulder" in n or "clavicle" in n:
        return 0.05
    if "forearm" in n:
        return 0.04
    if "arm" in n:
        return 0.05
    if "hand" in n:
        return 0.035
    return 0.02


# ------------------------------------------------------------------ mannequin (built in rest pose)
bm = bmesh.new()
deform = bm.verts.layers.deform.verify()
groups = {}
mat_index = {"shirt": 0, "pants": 1, "skin": 2}
for b in arm.data.bones:
    h, t = arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local
    L = (t - h).length
    if L < 1e-4 or any(k in b.name.lower() for k in ("finger", "thumb", "end")):
        continue
    r = radius_of(b.name, L) * THICK
    gi = groups.setdefault(b.name, len(groups))
    d = (t - h).normalized()
    rot = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    if "head" in b.name.lower():
        geom = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=r)
        c = (h + t) / 2 + d * 0.04
        mtx = Matrix.Translation(c) @ Matrix.Diagonal((0.85, 0.95, 1.15, 1)) @ rot
    else:
        geom = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=r, radius2=r * 0.85, depth=L + r)
        mtx = Matrix.Translation((h + t) / 2) @ rot
    vs = geom["verts"]
    bmesh.ops.transform(bm, matrix=mtx, verts=vs)
    for v in vs:
        v[deform][gi] = 1.0
    for f in {f for v in vs for f in v.link_faces}:
        f.material_index = mat_index[part_of(b.name)]
        f.smooth = True
me = bpy.data.meshes.new("body")
bm.to_mesh(me)
body = bpy.data.objects.new("body", me)
sc.collection.objects.link(body)
for k in ("shirt", "pants", "skin"):
    me.materials.append(M[k])
for name, gi in sorted(groups.items(), key=lambda x: x[1]):
    body.vertex_groups.new(name=name)
body.modifiers.new("arm", "ARMATURE").object = arm

# ------------------------------------------------------------------ motion extent -> ground + camera
MAX_SEC = float(argv[5]) if len(argv) > 5 else 0
if MAX_SEC > 0:
    n_src = min(n_src, int(MAX_SEC * SRC_FPS))
pb_hips = arm.pose.bones[0]
pb_head = next(p for p in arm.pose.bones if p.name.lower() == "head")
# ground-truth joints in BlazePose numbering (bone head = joint centre; foot index = toe tip)
GT_JOINTS = {11: ("LeftArm", "head"), 12: ("RightArm", "head"), 13: ("LeftForeArm", "head"),
             14: ("RightForeArm", "head"), 15: ("LeftHand", "head"), 16: ("RightHand", "head"),
             23: ("LeftUpLeg", "head"), 24: ("RightUpLeg", "head"), 25: ("LeftLeg", "head"),
             26: ("RightLeg", "head"), 27: ("LeftFoot", "head"), 28: ("RightFoot", "head"),
             31: ("LeftToeBase", "tail"), 32: ("RightToeBase", "tail")}
lows, hips, head_minus_hip, gt = [], [], [], []
for f in range(1, n_src + 1, 5):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    vv = ev.data.vertices
    zs = [(ev.matrix_world @ vv[i].co) for i in range(0, len(vv), 7)]
    lows.append(min(z.z for z in zs))
    hips.append(arm.matrix_world @ pb_hips.head)
    head_minus_hip.append((arm.matrix_world @ pb_head.head).z - hips[-1].z)   # < 0 => upside down
    gt.append({j: list(arm.matrix_world @ getattr(arm.pose.bones[b], ht)) for j, (b, ht) in GT_JOINTS.items()})
import json
floor = sorted(lows)[max(0, len(lows) // 20)]          # 5th percentile of the lowest body point
xs, ys = [p.x for p in hips], [p.y for p in hips]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
span = max(max(xs) - min(xs), max(ys) - min(ys)) + 2.2

bpy.ops.mesh.primitive_plane_add(size=40, location=(cx, cy, floor))
ground = bpy.context.object
gm = bpy.data.materials.new("floor")
gm.use_nodes = True
nt = gm.node_tree
chk = nt.nodes.new("ShaderNodeTexChecker")
chk.inputs["Scale"].default_value = 40
chk.inputs["Color1"].default_value = (0.55, 0.55, 0.52, 1)
chk.inputs["Color2"].default_value = (0.45, 0.45, 0.43, 1)
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
ground.data.materials.append(gm)

# start-pose facing direction (hips forward) defines azimuth 0 = front view
# reference frame = the trick itself (most upside-down sample), not the T-pose calibration at the clip start
k_ref = min(range(len(head_minus_hip)), key=lambda i: head_minus_hip[i]) if min(head_minus_hip) < 0 else 0
sc.frame_set(1 + 5 * k_ref)
left =(arm.matrix_world @ arm.pose.bones["LeftUpLeg"].head) - (arm.matrix_world @ arm.pose.bones["RightUpLeg"].head)
fwd = left.cross(Vector((0, 0, 1)))                    # facing = left-hip direction x up
fwd.z = 0
fwd = fwd.normalized() if fwd.length > 1e-3 else Vector((0, -1, 0))
a = math.radians(AZ)
view = Matrix.Rotation(a, 3, "Z") @ fwd
# camera follows the (smoothed) hip position sideways, keeps a constant viewing direction and distance,
# so the body fills about half of the frame height like a phone video of a person a few metres away
dist = 4.2
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 32
sc.collection.objects.link(cam)
sc.camera = cam
k = 7                                                   # moving-average window over the sampled hips
sm = [Vector((sum(p.x for p in hips[max(0, i - k):i + k + 1]) / len(hips[max(0, i - k):i + k + 1]),
              sum(p.y for p in hips[max(0, i - k):i + k + 1]) / len(hips[max(0, i - k):i + k + 1]), 0))
      for i in range(len(hips))]
rot = (-view).to_track_quat("-Z", "Y").to_euler()
look_down = math.radians(4)
for i, f in enumerate(range(1, n_src + 1, 5)):
    tgt = Vector((sm[i].x, sm[i].y, floor + 0.85))
    cam.location = tgt + view * dist + Vector((0, 0, 0.25))
    cam.rotation_euler = (rot.x - look_down, rot.y, rot.z)
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30) + a)
sc.collection.objects.link(sun)
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.66, 0.72, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
sc.world = world

# ------------------------------------------------------------------ render settings
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y = RES * 4 // 3, RES
sc.render.fps = FPS
sc.frame_start, sc.frame_end, sc.frame_step = 1, n_src, SRC_FPS // FPS
try:                                   # Blender 5.x: video output is a separate media type
    sc.render.image_settings.media_type = "VIDEO"
except (AttributeError, TypeError):
    pass
sc.render.image_settings.file_format = "FFMPEG"
sc.render.ffmpeg.format = "MPEG4"
sc.render.ffmpeg.codec = "H264"
sc.render.filepath = OUT
with open(OUT.rsplit(".", 1)[0] + ".json", "w") as fh:   # metadata + ground truth for every rendered frame
    json.dump({"bvh": BVH, "azimuth": AZ, "body": BODY, "fps": FPS, "head_minus_hip": head_minus_hip,
               "floor_z": floor, "body_lowest_z": lows, "view_dir": list(view), "gt_world_zup": gt}, fh)
if "--no-render" in sys.argv:
    sys.exit(0)
bpy.ops.render.render(animation=True)
print(f"RENDERED {OUT} frames={n_src // (SRC_FPS // FPS)} floor={floor:.3f} span={span:.2f}")
