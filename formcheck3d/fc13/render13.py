"""render13 — 13번 카프 레이즈 컷 렌더 (서 있는 자세 · 매트 그레이 마네킹 · 스튜디오).

    blender -b --factory-startup -noaudio -P fc13/render13.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: side | foot | three
포즈는 specs_13.json(솔버가 발목 폄만 바꾼 스펙)을 그대로 적용한다. 렌더 뒤 **메시로**
뒤꿈치 높이·발끝 접지를 다시 재고 qc.gate13 으로 판정한다.
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = "/workspace/work/avsb/fc13"
sys.path.insert(0, HERE)
sys.path.insert(0, "/workspace/work/avsb/shared")
sys.path.insert(0, "/workspace/work/avsb/fc01")
import pose_bl as PB
import pose_v4 as P4
import spine as SP
import skeleton as SK
import body_material as BM
import balance as BAL
import qc as QC
import com_validator as CV
import lighting as LT

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 28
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


# ---------------------------------------------------------------- 발광(hl)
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
if float(spec.get("root_pitch", 0.0)):
    D = P4.apply_root(D, float(spec["root_pitch"]), toe_follow=not bool(spec.get("toe_flat", False)))
_shift = np.asarray(spec.get("_shift", [0, 0, 0]), float)
rig.apply(D, root_shift=_shift)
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
# 메시 접지 보정 — 솔버의 sole 모델(선)과 메시 살은 3 mm 남짓 다르다. 발(발끝·발바닥) 메시의
# 최저점이 z=0 이 되도록 몸을 한 번 더 내린다(그 뒤 뒤꿈치 높이를 메시로 잰다).
_fid0 = vgroup(["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"])
_dz = -float(co[_fid0][:, 2].min())
if abs(_dz) > 1e-5:
    _shift = _shift + np.array([0.0, 0.0, _dz])
    rig.apply(D, root_shift=_shift)
    bpy.context.view_layer.update()
    co = all_co()
    POS = {k: np.asarray(v, float) for k, v in rig.pos.items()}
    print("MESH_GROUND_MM", round(_dz * 1000, 2))

# 바닥(매트 그레이)
mat = bpy.data.materials.new("mat_floor")
mat.use_nodes = True
b = mat.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1)
b.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0, 0, 0))
floor = bpy.context.object
floor.name = "floor"
floor.data.materials.append(mat)          # 카메라 프레임 계산에서 제외된다

# ---------------------------------------------------------------- 실측(메시)
# 뒤꿈치·발허리는 **rest 좌표**로 고른다 — 포즈된 y 로 고르면 발목·아킬레스 살이 섞여
#   뒤꿈치가 60 mm 낮게 나온다(13B 실측: 잘못 고른 값 46.9 vs 진짜 뒤꿈치 109).
REST = np.array([mesh.matrix_world @ v.co for v in me.vertices], float)   # rest(월드 m)
FOOT = {}
for s in ("Left", "Right"):
    fid = vgroup([f"{s}Foot"], thr=0.3)
    tid = vgroup([f"{s}ToeBase"], thr=0.3)
    qi = np.zeros(len(co), bool); qi[fid] = True
    # rest 좌표는 월드 절대값(m, 발바닥 z=0) — 발바닥 쪽 살은 z < 20 mm
    heel_i = [i for i in fid if REST[i][1] > 0.020 and REST[i][2] < 0.020]
    ball_i = [i for i in fid if -0.090 < REST[i][1] < -0.020 and REST[i][2] < 0.020]
    ank = POS[f"{s}Foot"]
    FOOT[s] = dict(heel_lift_mm=round(float(co[heel_i][:, 2].min()) * 1000, 1) if heel_i else None,
                   toe_gap_mm=round(float(co[tid][:, 2].min()) * 1000, 1) if tid else None,
                   ball_gap_mm=round(float(co[ball_i][:, 2].min()) * 1000, 1) if ball_i else None,
                   ankle_z_mm=round(float(ank[2]) * 1000, 1),
                   foot_min_mm=round(float(co[fid][:, 2].min()) * 1000, 1))
    t = POS[f"{s}ToeBase"]
    FOOT[s]["foot_pitch_deg"] = round(float(np.degrees(np.arctan2(ank[2] - t[2],
                                                                 abs(float(ank[1] - t[1])) + 1e-9))), 1)
MEAS = P4.measure(rig, D, spec)
gpos, lift = sk.ground(POS, D)
c, _segs, _m = sk.com(gpos, body_mass_kg=float(spec.get("body_mass_kg", 75.0)))
sup, patches = sk.support(gpos, D, "forefoot")
hull = [np.array(p) for p in sup["hull"]]
margin = float(CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
MESH = dict(foot=FOOT, knee_flexion=round(float(MEAS["Left"]["knee_flexion"]), 1),
            torso=round(float(MEAS["torso_incline"]), 1),
            heel_lift_mm=round(0.5 * (FOOT["Left"]["heel_lift_mm"] + FOOT["Right"]["heel_lift_mm"]), 1),
            toe_gap_mm=round(0.5 * (FOOT["Left"]["toe_gap_mm"] + FOOT["Right"]["toe_gap_mm"]), 1),
            ball_gap_mm=round(0.5 * (FOOT["Left"]["ball_gap_mm"] + FOOT["Right"]["ball_gap_mm"]), 1),
            plantar_deg=round(float(spec.get("plantar_deg", 0.0)), 1),
            margin_mm=round(margin, 1), com_ap_mm=round(float(-c[1]) * 1000.0, 1))
QCM = QC.calf_checks(MESH, intent=("partial" if str(variant).endswith("A") else "full"))
QV, QF, QW = QC.prone_verdict(QCM)
MESH["qc"] = dict(verdict=QV, fails=QF, warnings=QW, checks=QCM)

# ---------------------------------------------------------------- 카메라/렌더
sc = bpy.context.scene
print("LIGHT", LT.apply(sc, preset=os.environ.get("FC_LIGHT", "studio")))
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


RES = {"side": (960, 560), "foot": (900, 600), "three": (900, 700)}
pts = [p for p in co[::9]]
for _o in bpy.data.objects:
    if _o.type != "MESH" or _o is mesh or _o.name.startswith(("mat_floor", "studio_floor", "floor")):
        continue
    _mw = _o.matrix_world
    pts += [tuple(_mw @ Vector(c)) for c in _o.bound_box]

if tag == "side":
    W, H = RES[tag]
    ys = [float(p[1]) for p in pts]
    fp = [(0.0, y, 0.0) for y in np.linspace(min(ys), max(ys), 12)]
    fit_camera(list(pts) + fp, 4.0, 4.0, W, H, margin=0.05)
    print("SIDE_FIT n=%d ptsmin=%s ptsmax=%s cam=%s" % (
        len(pts), np.round(np.min(np.array(pts), axis=0), 2), np.round(np.max(np.array(pts), axis=0), 2),
        {k: (round(v, 3) if isinstance(v, float) else v) for k, v in CAM.items()}))
elif tag == "three":
    W, H = RES[tag]
    fit_camera(pts, 40.0, 10.0, W, H, margin=0.05)
elif tag == "foot":
    # 발 1:1 — 뒤꿈치 높이(mm)가 카드의 증거다. 발 바깥 12°·4° 높이에서 정측면으로.
    W, H = RES[tag]
    fid = vgroup(["LeftFoot", "LeftToeBase"])
    P = co[fid]
    pts2 = list(P) + [np.array([p[0], p[1], 0.0]) for p in P[::4]]
    fit_camera(pts2, 16.0, 4.0, W, H, margin=0.18)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
try:
    import mannequin_gear as _MG
    _gear_hl = _MG.finalize_gear(mesh)
    if _gear_hl:
        print("GEAR_HL", _gear_hl)
except Exception as _e:
    print("GEAR_HL skipped:", _e)
bpy.ops.render.render(write_still=True)

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM, mesh=MESH, qc=MESH["qc"],
           spec={k: v for k, v in spec.items() if isinstance(v, (int, float, str, list, dict))},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine", "neck", "Head", "LeftArm", "LeftForeArm", "LeftHand",
                            "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase")})
with open(os.environ.get("FC_MANIFEST", f"{HERE}/_manifest_{variant}.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps(dict(variant=variant, tag=tag, heel=MESH["heel_lift_mm"],
                             toe=MESH["toe_gap_mm"], ball=MESH["ball_gap_mm"],
                             qc=dict(verdict=QV, fails=QF, warnings=QW)), ensure_ascii=False))
