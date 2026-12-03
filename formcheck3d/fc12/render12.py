"""render12 — 12번 hip_thrust 컷 렌더 (벤치 + 힙 바벨 · 앙와위 기하).

    blender -b --factory-startup -noaudio -P render12.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: side | rib | three | front

포즈는 `specs_12.json` 의 pose_v4 각도 + `root_pitch`(-90 앙와위)로 잡고,
**상배부가 패드(z=450)에** 닿도록 몸을 옮긴 뒤 발바닥이 바닥에 닿게 z 를 마저 맞춘다.
바는 **골반 위에 얹힌다**(손은 바를 잡는다).
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = "/workspace/work/avsb/fc12"
AVSB = "/workspace/work/avsb"
for p in (HERE, f"{AVSB}/shared", f"{AVSB}/fc01", f"{AVSB}/fc03", f"{AVSB}/fc07"):
    if p not in sys.path:
        sys.path.insert(0, p)

import pose_bl as PB
import pose_v4 as P4
import spine as SP
import equipment as EQ
import grip as GRJ
import eval03 as E3
import finger_rig5 as F5
import body_material as BM
import lighting as LT
import mannequin_gear as MG

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 40
frame_variant = argv[5] if len(argv) > 5 else variant

BLEND = os.environ.get("FC_BLEND", f"{AVSB}/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
BM.apply(preset=os.environ.get("BODY_TONE", BM.DEFAULT))
if os.environ.get("FC_LIGHT", "studio") != "off":
    LT.apply(bpy.context.scene, preset=os.environ.get("FC_LIGHT", "studio"))
_w = bpy.context.scene.world
if _w is not None:
    _w.use_nodes = True
    for _n in _w.node_tree.nodes:
        if _n.type == "BACKGROUND":
            _n.inputs[0].default_value = (0.018, 0.019, 0.023, 1.0)

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects["char1"]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
SPE = json.load(open(specs_path))
spec = dict(SPE[variant])
if "spec" in spec:
    spec = dict(spec["spec"])

col = me.color_attributes["hl"]
for d in col.data:
    d.color = (0, 0, 0, 1)


def vgroup(names, thr=0.35):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices if any(g.group in want and g.weight > thr for g in v.groups)]


def set_hl(names, ch, val=1.0):
    want = {idx[n] for n in names if n in idx}
    for v in me.vertices:
        if any(g.group in want and g.weight > 0.35 for g in v.groups):
            c = list(col.data[v.index].color)
            c[ch] = max(c[ch], val)
            col.data[v.index].color = c


hl = spec.get("hl") or {}
set_hl(hl.get("red", []), 0)
set_hl(hl.get("green", []), 1)
me.update()

sk = E3.SK.load()
gr = GRJ.HandRig()


def pose_of(sp):
    rig2 = P4.make_rig(arm)
    D = P4.solve(rig2, sp)
    D = SP.apply(D, sp.get("torso", 0.0), profile=sp.get("profile", "neutral"))
    for side in ("Left", "Right"):
        rest = gr.rest_joints(side)
        mcp = rest["index"][0] - rest["pinky"][0]
        D, _ = E3.IK.twist_hand(D, side, sk.head, mcp, np.array([1.0, 0.0, 0.0]),
                                bones=F5.bone_names(side), palm_target=sp.get("palm"),
                                palm_rest=-gr.frame(side)["N"])
    D = P4.apply_root(D, float(sp.get("root_pitch", -90.0)))
    rig2.apply(D)
    bpy.context.view_layer.update()
    return D, rig2


def all_co():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    co = np.array([tuple(mesh.matrix_world @ v.co) for v in m2.vertices])
    ev.to_mesh_clear()
    return co


# ---------------------------------------------------------------- 벤치 · 바
bench = EQ.Bench(kind="flat_standard")
bar = EQ.Barbell(kind="olympic", plates=spec.get("plates_kg", [10, 10]))

D, rig = pose_of(spec)
POS = {k: np.array(v) for k, v in rig.pos.items()}
co = all_co()

# ① 발바닥을 바닥에 먼저 앉힌다(zmin=0) ② 그 상태에서 등이 닿는 높이를 벤치 상면으로 쓴다.
#    벤치 높이를 몸에 맞추는 편이(패드 두께 여유) 몸을 띄우는 것보다 정직하다.
feet_ids = vgroup(["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"], thr=0.5)
z_feet = float(co[feet_ids][:, 2].min()) if feet_ids else float(co[:, 2].min())
dz = -z_feet
upper = vgroup(["Spine02", "Spine01", "Spine"], thr=0.35)
z_back = float(co[upper][:, 2].min()) + dz if upper else float(co[:, 2].min()) + dz
PAD_Z = round(max(0.40, min(0.52, z_back)), 3)
# 발바닥이 바닥에 닿도록: 몸을 올린 뒤 발만 내려놓을 수는 없으니, 다리 각도로 맞춘다.
arm.location = (0.0, 0.0, dz)
bpy.context.view_layer.update()
co = all_co()
POS = {k: v + np.array([0.0, 0.0, dz]) for k, v in POS.items()}

# 벤치 위치 — 견갑(y) 이 패드 머리 쪽 끝에서 180 mm 안으로
sh_y = float(0.5 * (POS["LeftArm"][1] + POS["RightArm"][1]))
bench.place(y_m=sh_y + 0.18)
# 바 — 골반 위
hip_z = float(0.5 * (POS["LeftUpLeg"][2] + POS["RightUpLeg"][2]))
hip_y = float(0.5 * (POS["LeftUpLeg"][1] + POS["RightUpLeg"][1]))
bar_y = hip_y + float(spec.get("bar_y_off_m", 0.0))
bar_z = hip_z + bar.shaft_radius_m + 0.02
bar.hold(axis_z_m=bar_z, y_m=bar_y)

# ---------------------------------------------------------------- 메시(기구)
def mat(name, rgb, metallic=0.0, rough=0.4):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


M_STEEL = mat("bar_steel", (0.62, 0.64, 0.68), 1.0, 0.22)
M_PLATE = mat("bar_plate", (0.10, 0.105, 0.12), 0.85, 0.42)
M_PAD = mat("bench_pad", (0.055, 0.058, 0.066), 0.0, 0.75)


def add_box(c, s, m, name):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=c)
    ob = bpy.context.object
    ob.scale = (s[0] / 2, s[1] / 2, s[2] / 2)
    ob.name = name
    ob.data.materials.append(m)
    return ob


_bzz = PAD_Z - bench.top_z_m               # 패드 상면을 몸에 맞춘다
# 프레임(다리·빔)은 높이가 고정값으로 계산돼 있어 패드를 올리면 뜬다 — 이 컷은 **패드만**
# 그린다(측면 실루엣에서 벤치는 패드 윗면으로 읽힌다).
for pr in bench.mesh_primitives():
    if pr["material"] != "pad":
        continue
    c = list(pr["center"]); c[2] += _bzz
    add_box(c, pr["size"], M_PAD, "bench_" + pr["name"])
for pr in bar.mesh_primitives():
    c = pr["center"]
    if pr["kind"] == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=pr["radius_m"], depth=pr["length_m"],
                                            vertices=48, location=c)
        ob = bpy.context.object
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Vector(tuple(pr["axis"])).to_track_quat("Z", "Y")
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=c)
        ob = bpy.context.object
        ob.scale = (pr["size"][0] / 2, pr["size"][1] / 2, pr["size"][2] / 2)
    ob.name = pr["name"]
    ob.data.materials.append(M_PLATE if pr["material"] == "plate" else M_STEEL)

# 매트(바닥)
mt = bpy.data.materials.get("mat_floor_mat")
if mt is None:
    mt = bpy.data.materials.new("mat_floor_mat")
    mt.use_nodes = True
    mb = mt.node_tree.nodes["Principled BSDF"]
    mb.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1)
    mb.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0, 0, 0))
bpy.context.object.name = "mat_floor"
bpy.context.object.data.materials.append(mt)

# ---------------------------------------------------------------- 실측
co = all_co()
FEET = {}
for s in ("Left", "Right"):
    ids = vgroup([f"{s}Foot", f"{s}ToeBase"], thr=0.5)
    FEET[s] = dict(sole_mm=round(float(co[ids][:, 2].min()) * 1000.0, 1) if ids else None)
meas = P4.measure(rig, D, spec)

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = samples
sc.cycles.use_denoising = os.environ.get("DENOISE", "1") == "1"
sc.cycles.device = "CPU"
sc.cycles.max_bounces = int(os.environ.get("BOUNCES", "4"))
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.35
CAM = {}


def _basis(yaw, pitch):
    a, p = math.radians(yaw), math.radians(pitch)
    fwd = Vector((-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)))
    right = Vector((math.sin(a), math.cos(a), 0.0))
    return fwd, right, right.cross(fwd).normalized()


def fit_camera(pts, yaw, pitch, W, H, margin=0.06, dist=8.0, center=None):
    P = np.array([[p[0], p[1], p[2]] for p in pts], float)
    fwd, right, up = _basis(yaw, pitch)
    r, u = np.array(right), np.array(up)
    x, y = P @ r, P @ u
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    bw, bh = float(x.max() - x.min()), float(y.max() - y.min())
    m = max(0.02, margin)
    ortho = max(bw * max(W, H) / W, bh * max(W, H) / H) / (1.0 - 2 * m)
    cc = P.mean(0)
    cc = cc + r * (cx - float(cc @ r)) + u * (cy - float(cc @ u))
    if center is not None:
        cc = np.array(center, float)
    cd = bpy.data.cameras.new("cam")
    cd.type = "ORTHO"
    cd.ortho_scale = float(ortho)
    cd.clip_start = 0.01
    cd.clip_end = 100
    cam = bpy.data.objects.new("cam", cd)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(cc)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=float(yaw), pitch=float(pitch),
               target=[float(v) for v in cc])
    return cam


RES = {"side": (1240, 760), "rib": (1000, 720), "three": (980, 860), "front": (860, 760)}
_side_res = os.environ.get("FC_RES_SIDE", "")     # "WxH" — 이 환경의 data limit(2 GB)에서
if "x" in _side_res:                              # OIDN 이 OOM 나면 960x560 으로 낮춰 쓴다
    _w, _h = (int(x) for x in _side_res.lower().split("x"))
    RES["side"] = (_w, _h)
pts = [p for p in co[::9]]
for _o in bpy.data.objects:
    if _o.type != "MESH" or _o is mesh or _o.name.startswith(("mat_floor", "bench_", "bar_")):
        continue
    _mw = _o.matrix_world
    pts += [tuple(_mw @ Vector(c)) for c in _o.bound_box]
bp = [(-0.66, bar_y, bar_z), (0.66, bar_y, bar_z)]

if tag == "side":
    W, H = RES[tag]
    fit_camera(pts + bp, 6.0, 6.0, W, H, margin=0.05)
elif tag == "rib":
    W, H = RES[tag]
    ctr = np.asarray(POS["Spine02"], float)
    sub = [p for p in pts if abs(float(p[2]) - float(ctr[2])) < 0.24 and abs(float(p[1]) - float(ctr[1])) < 0.40]
    fit_camera(sub + bp, 6.0, 4.0, W, H, margin=0.08, center=ctr)
elif tag == "three":
    W, H = RES[tag]
    fit_camera(pts + bp, 42.0, 12.0, W, H, margin=0.06)
elif tag == "front":
    W, H = RES[tag]
    fit_camera(pts + bp, 88.0, 8.0, W, H, margin=0.06)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
try:
    print("GEAR", MG.finalize_gear(mesh))
except Exception as _e:
    print("GEAR skipped:", _e)
bpy.ops.render.render(write_still=True)

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM, feet=FEET,
           bench=dict(top_mm=round(PAD_Z * 1000, 1), y_m=round(bench.pos[1], 3)),
           bar=dict(y_m=round(bar_y, 4), z_m=round(bar_z, 4), r_mm=round(bar.shaft_radius_m * 1000, 1),
                    mass=bar.total_mass_kg),
           meas={k: ({kk: round(float(vv), 2) for kk, vv in v.items()} if isinstance(v, dict) else v)
                 for k, v in meas.items()},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine01", "Spine02", "Spine", "neck", "Head",
                            "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
                            "RightUpLeg", "RightLeg", "RightFoot")})
os.makedirs(os.path.dirname(os.environ.get("FC_MANIFEST", out)), exist_ok=True)
with open(os.environ.get("FC_MANIFEST", out + ".jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps(dict(variant=variant, tag=tag, feet=FEET,
                             torso=meas.get("torso_incline")), ensure_ascii=False))
