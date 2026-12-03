"""render14 — 14번 풀업 컷 렌더 (매달림 · 바 · 매트 그레이 마네킹).

    blender -b --factory-startup -noaudio -P fc14/render14.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: three | front | hand   (three = 3/4 상단 · 턱–바가 한 화면)
바는 equipment.PullupBar 규격(Ø32 · 높이 2400 · 폭 1200)으로 세운다.
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector, Matrix

HERE = "/workspace/work/avsb/fc14"
sys.path.insert(0, HERE)
sys.path.insert(0, "/workspace/work/avsb/shared")
sys.path.insert(0, "/workspace/work/avsb/fc01")
import pose_bl as PB
import pose_v4 as P4
import spine as SP
import skeleton as SK
import body_material as BM
import equipment as EQ
import lighting as LT
import qc as QC

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 26
frame_variant = argv[5] if len(argv) > 5 else variant

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
BM.apply(preset=os.environ.get("BODY_TONE", BM.DEFAULT))
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
SP_ = json.load(open(specs_path))
spec = dict(SP_[variant]["spec"])


def vgroup(names, thr=0.35):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


# ---------------------------------------------------------------- 발광
col = me.color_attributes["hl"]
for d in col.data:
    d.color = (0, 0, 0, 1)


def set_hl(names, ch, val=1.0):
    want = {idx[n] for n in names if n in idx}
    if not want:
        print("WARN missing groups", names)
    for v in me.vertices:
        if any(g.group in want and g.weight > 0.35 for g in v.groups):
            c = list(col.data[v.index].color)
            c[ch] = max(c[ch], val)
            col.data[v.index].color = c


hl = spec.get("hl") or {}
set_hl(hl.get("red", []), 0)
set_hl(hl.get("green", []), 1)
if hl.get("red") or hl.get("green"):
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    nb = [[] for _ in range(len(me.vertices))]
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        nb[a].append(b); nb[b].append(a)
    bm.free()
    arr = np.array([[c.color[0], c.color[1]] for c in col.data])
    flat = np.array([i for i in range(len(nb)) if nb[i]])
    for _ in range(2):
        acc = np.zeros_like(arr); cnt = np.zeros(len(arr))
        for i in flat:
            acc[i] = arr[nb[i]].sum(0); cnt[i] = len(nb[i])
        nz = cnt > 0
        arr[nz] = 0.55 * arr[nz] + 0.45 * (acc[nz] / cnt[nz][:, None])
    core = np.clip((arr.max(1) - 0.25) / 0.55, 0, 1)
    for i in range(len(arr)):
        col.data[i].color = (float(arr[i, 0] * core[i]), float(arr[i, 1] * core[i]), 0.0, 1.0)
me.update()

# ---------------------------------------------------------------- 포즈
sk = SK.load()
rig = P4.make_rig(arm)
D = P4.solve(rig, spec)
D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
rig.apply(D, root_shift=np.asarray(spec.get("_shift", [0, 0, 0]), float))
bpy.context.view_layer.update()


def all_co():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    co = np.array([mw @ v.co for v in m2.vertices])
    ev.to_mesh_clear()
    return co


co = all_co()
POS = {k: np.asarray(v, float) for k, v in rig.pos.items()}

# ---------------------------------------------------------------- 바 (equipment 규격)
bar = EQ.PullupBar("standard")
prim = bar.mesh_primitives()[0]
steel = bpy.data.materials.new("steel")
steel.use_nodes = True
bs = steel.node_tree.nodes["Principled BSDF"]
bs.inputs["Base Color"].default_value = (0.42, 0.44, 0.47, 1)
bs.inputs["Metallic"].default_value = 1.0
bs.inputs["Roughness"].default_value = 0.35
bpy.ops.mesh.primitive_cylinder_add(radius=prim["radius_m"], depth=prim["length_m"],
                                    location=tuple(prim["center"]), rotation=(0, math.pi / 2, 0))
bar_obj = bpy.context.object
bar_obj.name = "pullup_bar"
bar_obj.data.materials.append(steel)

# 바닥
mat = bpy.data.materials.new("mat_floor")
mat.use_nodes = True
bf = mat.node_tree.nodes["Principled BSDF"]
bf.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1)
bf.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0, 0, 0))
floor = bpy.context.object
floor.name = "floor"
floor.data.materials.append(mat)

# ---------------------------------------------------------------- 실측(메시)
BAR = np.array([0.0, spec.get("bar_y", 0.020), float(spec.get("bar_z_m", 2.40))])
head_i = vgroup(["Head"], thr=0.5)
chin_z = float(co[head_i][:, 2].min())
HAND = {}
for s in ("Left", "Right"):
    hid = vgroup([f"{s}Hand"], thr=0.5)          # 손바닥 살 — 손가락은 봉을 감싸므로 빼고 잰다
    P = co[hid]
    # 바 축(Along X)까지의 거리 — YZ 평면 거리
    d = np.sqrt((P[:, 1] - BAR[1]) ** 2 + (P[:, 2] - BAR[2]) ** 2)
    HAND[s] = dict(min_r_mm=round(float(d.min()) * 1000, 1),
                   contact_mm=round((float(d.min()) - bar.p["dia_mm"] / 2000.0) * 1000, 1),
                   x_mm=round(float(np.mean(P[:, 0])) * 1000, 1))
TOE = {s: round(float(np.asarray(POS[f"{s}ToeBase"], float)[2]) * 1000, 1) for s in ("Left", "Right")}
MEAS = P4.measure(rig, D, spec)
MESH = dict(chin_z_mm=round(chin_z * 1000, 1),
            chin_to_bar_mm=round((chin_z - BAR[2]) * 1000, 1),
            elbow_flexion=round(float(MEAS["Left"]["elbow_flexion"]), 1),
            shoulder_z_mm=round(0.5 * (float(POS["LeftArm"][2]) + float(POS["RightArm"][2])) * 1000, 1),
            shoulder_to_bar_mm=round((0.5 * (float(POS["LeftArm"][2]) + float(POS["RightArm"][2])) - BAR[2]) * 1000, 1),
            torso=round(float(MEAS["torso_incline"]), 1),
            grip_width_mm=round(float(abs(np.mean(co[vgroup(['LeftHand'], 0.5)][:, 0])
                                          - np.mean(co[vgroup(['RightHand'], 0.5)][:, 0]))) * 1000, 1),
            bar_contact_mm=round(0.5 * (HAND["Left"]["contact_mm"] + HAND["Right"]["contact_mm"]), 1),
            hand=HAND, toe_z_mm=TOE,
            foot_clearance_mm=min(float(POS["LeftToeBase"][2]), float(POS["RightToeBase"][2])) * 1000.0,
            bar=dict(z_mm=round(float(BAR[2]) * 1000, 1), dia_mm=bar.p["dia_mm"], width_mm=bar.p["width_mm"]))
QCM = QC.pullup_checks(MESH, intent=("below" if str(variant).endswith("A") else "over"))
QV, QF, QW = QC.prone_verdict(QCM)
MESH["qc"] = dict(verdict=QV, fails=QF, warnings=QW, checks=QCM)

# ---------------------------------------------------------------- 카메라/렌더
sc = bpy.context.scene
print("LIGHT", LT.apply(sc, preset=os.environ.get("FC_LIGHT", "studio"))["preset"])
sc.render.engine = "CYCLES"
sc.cycles.samples = samples
sc.cycles.use_denoising = os.environ.get("DENOISE", "1") == "1"
sc.cycles.device = "CPU"
sc.cycles.max_bounces = int(os.environ.get("BOUNCES", "4"))
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.35
CAM = {}


def _basis(yaw, pitch):
    a, p = math.radians(yaw), math.radians(pitch)
    fwd = Vector((-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)))
    right = Vector((math.sin(a), math.cos(a), 0.0))
    up = right.cross(fwd).normalized()
    return fwd, right, up


def fit_camera(pts, yaw, pitch, W, H, margin=0.06, dist=8.0):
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
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"; cam_d.ortho_scale = float(ortho)
    cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(cc)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=float(yaw), pitch=float(pitch),
               target=[float(v) for v in cc])


RES = {"three": (860, 690), "front": (820, 690), "hand": (900, 620)}
# 상단 크롭: 바(y=0.02,z=2.4) ~ 가슴(어깨 −0.22 m)까지 + 손
upper = [np.asarray(POS[b], float) for b in ("Head", "neck", "LeftArm", "RightArm", "LeftHand", "RightHand",
                                              "Spine02", "Hips")]
upper += [co[i] for i in vgroup(["Head"], 0.5)[::9]]
upper += [co[i] for i in vgroup(["CORE"], 0.4)[::25]]
upper += [co[i] for i in vgroup(["PECS_STERNAL", "PECS_CLAVICULAR"], 0.4)[::25]]
upper += [np.array([-0.30, BAR[1], BAR[2]]), np.array([0.30, BAR[1], BAR[2]])]
if tag == "three":
    W, H = RES[tag]
    # 고정 프레임 — 바 위 머리끝(2.65 m)부터 가슴(1.85 m)까지. 자동 fit 은 머리를 잘랐다.
    fit_camera([(0.0, 0.0, 1.85), (0.0, 0.0, 2.68), (-0.40, BAR[1], BAR[2]), (0.40, BAR[1], BAR[2])],
               42.0, 4.0, W, H, margin=0.02)
elif tag == "front":
    W, H = RES[tag]
    fit_camera(upper, 86.0, 4.0, W, H, margin=0.10)
elif tag == "hand":
    W, H = RES[tag]
    hid = vgroup(["LeftHand"] + [f"L_{f}_{k}" for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
                 + ["L_thumb_meta", "L_thumb_prox", "L_thumb_dist"])
    P = co[hid]
    pts2 = list(P[::2]) + [np.array([-0.34, BAR[1], BAR[2]]), np.array([0.02, BAR[1], BAR[2]])]
    fit_camera(pts2, 34.0, 12.0, W, H, margin=0.08)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
try:
    import mannequin_gear as _MG
    _g = _MG.finalize_gear(mesh)
    if _g:
        print("GEAR_HL", _g)
except Exception as _e:
    print("GEAR_HL skipped:", _e)
bpy.ops.render.render(write_still=True)

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM, mesh=MESH, qc=MESH["qc"],
           spec={k: v for k, v in spec.items() if isinstance(v, (int, float, str, list, dict))},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine", "neck", "Head", "LeftArm", "LeftForeArm", "LeftHand")})
with open(os.environ.get("FC_MANIFEST", f"{HERE}/_manifest_{variant}.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps(dict(variant=variant, tag=tag, chin=MESH["chin_to_bar_mm"],
                             elbow=MESH["elbow_flexion"], contact=MESH["bar_contact_mm"],
                             qc=dict(verdict=QV, fails=QF, warnings=QW)), ensure_ascii=False))
