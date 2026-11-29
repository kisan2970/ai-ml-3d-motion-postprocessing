"""Blender로 CMU BVH 동작을 간단한 마네킹에 입혀 영상으로 렌더링.

실행: blender -b --factory-startup --python render_bvh.py -- <입력.bvh> <출력.mp4> [카메라 방향=90] [마네킹=0] [해상도=480]
영상 옆에 프레임별 정답 관절을 json으로 같이 저장한다.
"""
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

# 명령줄 인자: 입력 BVH, 출력 mp4, 카메라 방향, 마네킹 종류, 해상도
argv = sys.argv[sys.argv.index("--") + 1:]
BVH, OUT = argv[0], argv[1]
AZ = float(argv[2]) if len(argv) > 2 else 90.0
BODY = int(argv[3]) if len(argv) > 3 else 0
RES = int(argv[4]) if len(argv) > 4 else 480
SCALE, SRC_FPS, FPS = 0.056444, 120, 24

PALETTES = [  # 셔츠, 바지, 피부 색
    ((0.10, 0.25, 0.55), (0.08, 0.08, 0.09), (0.80, 0.60, 0.48)),
    ((0.70, 0.15, 0.12), (0.20, 0.25, 0.35), (0.55, 0.38, 0.28)),
    ((0.85, 0.85, 0.82), (0.30, 0.22, 0.15), (0.92, 0.75, 0.62)),
]
THICK = [1.0, 1.25, 0.85][BODY % 3]

# 장면: BVH 불러오기
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_anim.bvh(filepath=BVH, global_scale=SCALE, frame_start=1, use_fps_scale=False,
                        update_scene_duration=True, rotate_mode="NATIVE", axis_forward="-Z", axis_up="Y")
arm = next(o for o in sc.objects if o.type == "ARMATURE")
n_src = int(arm.animation_data.action.frame_range[1])


# 재질 (색) 만들기
def mat(name, rgb, rough=0.7):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = rough
    return m


shirt, pants, skin = PALETTES[BODY % 3]
M = {"shirt": mat("shirt", shirt), "pants": mat("pants", pants), "skin": mat("skin", skin)}


# 뼈 이름으로 셔츠 / 바지 / 피부 구분
def part_of(bone):
    n = bone.lower()
    if "head" in n or "neck" in n:
        return "skin"
    if any(k in n for k in ("hand", "finger", "thumb", "forearm")):
        return "skin"
    if any(k in n for k in ("upleg", "leg", "foot", "toe", "hipjoint")):
        return "pants"
    return "shirt"


# 뼈 이름으로 굵기 정하기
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


# 마네킹: 뼈마다 원기둥 하나씩 만들고 뼈대에 붙임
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

# 바닥과 카메라 위치 정하기
MAX_SEC = float(argv[5]) if len(argv) > 5 else 0
if MAX_SEC > 0:
    n_src = min(n_src, int(MAX_SEC * SRC_FPS))
pb_hips = arm.pose.bones[0]
pb_head = next(p for p in arm.pose.bones if p.name.lower() == "head")
# 정답 관절 (BlazePose 번호로 저장)
GT_JOINTS = {11: ("LeftArm", "head"), 12: ("RightArm", "head"), 13: ("LeftForeArm", "head"),
             14: ("RightForeArm", "head"), 15: ("LeftHand", "head"), 16: ("RightHand", "head"),
             23: ("LeftUpLeg", "head"), 24: ("RightUpLeg", "head"), 25: ("LeftLeg", "head"),
             26: ("RightLeg", "head"), 27: ("LeftFoot", "head"), 28: ("RightFoot", "head"),
             31: ("LeftToeBase", "tail"), 32: ("RightToeBase", "tail")}
lows, highs, hips, head_minus_hip, gt = [], [], [], [], []
# 5프레임마다(120 fps를 24 fps로) 몸 높이, 골반 위치, 정답 관절 기록
for f in range(1, n_src + 1, 5):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    vv = ev.data.vertices
    zs = [(ev.matrix_world @ vv[i].co) for i in range(0, len(vv), 7)]
    lows.append(min(z.z for z in zs))
    highs.append(max(z.z for z in zs))
    hips.append(arm.matrix_world @ pb_hips.head)
    head_minus_hip.append((arm.matrix_world @ pb_head.head).z - hips[-1].z)   # 0보다 작으면 뒤집힌 자세
    gt.append({j: list(arm.matrix_world @ getattr(arm.pose.bones[b], ht)) for j, (b, ht) in GT_JOINTS.items()})
import json
floor = sorted(lows)[max(0, len(lows) // 20)]          # 가장 낮은 점의 5 백분위를 바닥으로
xs, ys = [p.x for p in hips], [p.y for p in hips]
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
span = max(max(xs) - min(xs), max(ys) - min(ys)) + 2.2

# 체크무늬 바닥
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

# 카메라 방향 0 = 정면. 가장 뒤집힌 프레임의 몸 방향 기준
k_ref = min(range(len(head_minus_hip)), key=lambda i: head_minus_hip[i]) if min(head_minus_hip) < 0 else 0
sc.frame_set(1 + 5 * k_ref)
left =(arm.matrix_world @ arm.pose.bones["LeftUpLeg"].head) - (arm.matrix_world @ arm.pose.bones["RightUpLeg"].head)
fwd = left.cross(Vector((0, 0, 1)))                    # 정면 = 왼쪽 골반 방향 x 위쪽
fwd.z = 0
fwd = fwd.normalized() if fwd.length > 1e-3 else Vector((0, -1, 0))
a = math.radians(AZ)
view = Matrix.Rotation(a, 3, "Z") @ fwd
# 카메라는 거리를 유지하면서 골반을 옆으로 따라감
dist = 4.2
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 32
sc.collection.objects.link(cam)
sc.camera = cam
# 골반 위치를 앞뒤 7개씩 평균 내서 카메라가 부드럽게 움직이게
k = 7
sm = [Vector((sum(p.x for p in hips[max(0, i - k):i + k + 1]) / len(hips[max(0, i - k):i + k + 1]),
              sum(p.y for p in hips[max(0, i - k):i + k + 1]) / len(hips[max(0, i - k):i + k + 1]), 0))
      for i in range(len(hips))]
rot = (-view).to_track_quat("-Z", "Y").to_euler()
look_down = math.radians(4)
top = sorted(highs)[int(len(highs) * 0.95)] - floor     # 몸 꼭대기 높이의 95 백분위
aim = 0.85 if top < 2.0 else 0.5 * top                  # 다리를 위로 드는 동작이면 카메라를 더 높게
for i, f in enumerate(range(1, n_src + 1, 5)):
    tgt = Vector((sm[i].x, sm[i].y, floor + aim))
    cam.location = tgt + view * dist + Vector((0, 0, 0.25))
    cam.rotation_euler = (rot.x - look_down, rot.y, rot.z)
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

# 조명과 배경
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30) + a)
sc.collection.objects.link(sun)
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.66, 0.72, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
sc.world = world

# 렌더링 설정
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y = RES * 4 // 3, RES
sc.render.fps = FPS
sc.frame_start, sc.frame_end, sc.frame_step = 1, n_src, SRC_FPS // FPS
try:                                   # Blender 5.x에서는 영상 출력 설정이 따로 있음
    sc.render.image_settings.media_type = "VIDEO"
except (AttributeError, TypeError):
    pass
sc.render.image_settings.file_format = "FFMPEG"
sc.render.ffmpeg.format = "MPEG4"
sc.render.ffmpeg.codec = "H264"
sc.render.filepath = OUT
with open(OUT.rsplit(".", 1)[0] + ".json", "w") as fh:   # 프레임별 정답 관절 저장
    json.dump({"bvh": BVH, "azimuth": AZ, "body": BODY, "fps": FPS, "head_minus_hip": head_minus_hip,
               "floor_z": floor, "body_lowest_z": lows, "view_dir": list(view), "gt_world_zup": gt}, fh)
if "--no-render" in sys.argv:
    sys.exit(0)
bpy.ops.render.render(animation=True)
print(f"RENDERED {OUT} frames={n_src // (SRC_FPS // FPS)} floor={floor:.3f} span={span:.2f}")
