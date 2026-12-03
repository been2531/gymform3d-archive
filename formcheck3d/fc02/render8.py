"""render8 — 02번 squat_knees 컷 렌더 (공용 밸런스 IK 해 + 전두면 무릎 내밈) (formcheck_rig_v5.blend + pose_v4 rev.6 + 공용 CoM 검증기)

    blender -b --factory-startup -noaudio -P render6.py -- <specs> <variant> <tag> <out.png> [samples] [frame_variant]

tag: hand | foot | side | front | three
frame_variant: 카메라 프레임을 맞출 기준 변형(기본 01B) — A/B가 같은 화면을 공유한다.
rev.8: 지지면(Support Polygon)·전신 CoM 수직투영을 shared/com_validator.py 로 계산해 매니페스트에 남긴다.
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = "/workspace/work/avsb/fc02"
sys.path.insert(0, HERE)
sys.path.insert(0, "/workspace/work/avsb/shared")
sys.path.insert(0, "/workspace/work/avsb/fc01")
import pose_bl as PB
import pose_v4 as P4
import frontal_pose as FP
import hand_deform as HD
import finger_rig5 as F5
import com_validator as CV
from foot_level import solve_level

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 40
frame_variant = argv[5] if len(argv) > 5 else "01B"

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig_v5.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]

# --- 공용 바디 톤(shared/body_material.py). 2026-12-03 rev.2 matte_gray 로 01~09 톤 통일.
#     이 렌더러만 BM.apply 를 부르지 않아 카드만 흰 석고색(clay 0.8 / rough 0.44)으로 남아 있었다.
import body_material as BM
TONE = BM.apply(preset=os.environ.get("BODY_TONE", BM.DEFAULT))
print("BODY_TONE", BM.describe(TONE["cfg"]))
me = mesh.data

if os.environ.get("HL_EMIT"):
    nt = me.materials[0].node_tree
    n = nt.nodes.get("HL_EMIT")
    n.inputs[1].default_value = float(os.environ["HL_EMIT"])

SP = json.load(open(specs_path))
spec = dict(SP[variant])
spec.setdefault("fingers", "relaxed_open")
hl = spec.get("hl", {})

# ---------------------------------------------------------------- highlight
col = me.color_attributes["hl"]
for d in col.data:
    d.color = (0, 0, 0, 1)
idx = {g.name: g.index for g in mesh.vertex_groups}


def set_hl(names, ch, val=1.0):
    want = {idx[n] for n in names if n in idx}
    if not want:
        print("WARN missing groups", names)
    for v in me.vertices:
        if any(g.group in want and g.weight > 0.35 for g in v.groups):
            c = list(col.data[v.index].color)
            c[ch] = max(c[ch], val)
            col.data[v.index].color = c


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
    for _ in range(3):
        acc = np.zeros_like(arr); cnt = np.zeros(len(arr))
        for i in flat:
            acc[i] = arr[nb[i]].sum(0); cnt[i] = len(nb[i])
        nz = cnt > 0
        arr[nz] = 0.55 * arr[nz] + 0.45 * (acc[nz] / cnt[nz][:, None])
    core = np.clip((arr.max(1) - 0.25) / 0.55, 0, 1)          # 경계만 부드럽게, 코어는 선명하게
    for i in range(len(arr)):
        col.data[i].color = (float(arr[i, 0] * core[i]), float(arr[i, 1] * core[i]), 0.0, 1.0)
me.update()

# ---------------------------------------------------------------- pose
rig = P4.make_rig(arm)


def pose_with(sp):
    rig2 = P4.make_rig(arm)
    rig2.apply(FP.solve(rig2, sp))
    bpy.context.view_layer.update()
    return rig2


def all_co():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    co = np.array([mw @ v.co for v in m2.vertices])
    ev.to_mesh_clear()
    return co


# ---------------------------------------------------------------- 발 уровень 보정
def _vgroup(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


_FOOT_IDS = {s: _vgroup([f"{s}Foot", f"{s}ToeBase"]) for s in ("Left", "Right")}


def _feet_probe(sp):
    """포즈 후 좌·우 발바닥의 (앞꿈치 z, 뒤꿈치 z, 최저 z) 를 잰다."""
    r = P4.make_rig(arm)
    r.apply(FP.solve(r, sp))
    bpy.context.view_layer.update()
    c = all_co()
    out = {}
    for sd in ("Left", "Right"):
        A = c[_FOOT_IDS[sd]]
        ay = float(r.pos[f"{sd}Foot"][1])
        heel = A[A[:, 1] > ay + 0.03]
        toe = A[A[:, 1] < ay - 0.12]
        out[sd] = dict(
            heel=float(heel[:, 2].min()) if len(heel) else None,
            toe=float(toe[:, 2].min()) if len(toe) else None,
            zmin=float(A[:, 2].min()),
        )
    return out


def level_feet(sp, **_kw):
    """메시 재레벨링 없음 — 좌우 비대칭 보정은 해석 sole 모델(balance.LegGeometry.level_feet)이 한다.

    (메시에서 재보정하면 뒤꿈치 든 자세에서 접지 정점 선택이 불연속이라 진동했고, 한쪽 뒤꿈치만 9mm 들린
     자세가 나왔다 — probe_pose.level_feet 주석 참조. 스펙은 solve_01 이 낸 값을 그대로 쓴다.)
    """
    return dict(sp)


spec = level_feet(spec)
if frame_variant in SP:
    SP[frame_variant] = level_feet(SP[frame_variant])

# 1) 기준 변형으로 프레임 먼저 계산
ref_rig = P4.make_rig(arm)
ref_rig.apply(FP.solve(ref_rig, SP[frame_variant]))
bpy.context.view_layer.update()
co_ref = all_co()
zmin_ref = float(co_ref[:, 2].min())
co_ref = co_ref - np.array([0, 0, zmin_ref])
top = float(co_ref[:, 2].max())
ymin, ymax = float(co_ref[:, 1].min()), float(co_ref[:, 1].max())
ref_pos = {k: np.array(v) - np.array([0, 0, zmin_ref]) for k, v in ref_rig.pos.items()}


# 2) 실제 변형 포즈
rig.apply(FP.solve(rig, spec))
bpy.context.view_layer.update()
co = all_co()
zmin = float(co[:, 2].min())
arm.location = (0.0, 0.0, -zmin)
bpy.context.view_layer.update()
co = all_co()
POS = {k: np.array(v) + np.array([0, 0, arm.location.z]) for k, v in rig.pos.items()}

# ---------------------------------------------------------------- 접지 실측
def group_verts(name, thr=0.5):
    gi = idx[name]
    return [v.index for v in me.vertices if {g.group: g.weight for g in v.groups}.get(gi, 0) > thr]


z0 = float(co[:, 2].min())
heel_gap = ball_gap = toe_gap = None
heel_pt = None
for side in ("Left",):
    ankle_y = float(POS[f"{side}Foot"][1])
    foot = group_verts(f"{side}Foot")
    toes = group_verts(f"{side}ToeBase")
    heel = [i for i in foot if co[i, 1] >= ankle_y + 0.020]
    ball = [i for i in foot if co[i, 1] < ankle_y + 0.020]
    if heel:
        j = min(heel, key=lambda i: co[i, 2])
        heel_gap = float(co[j, 2]) - z0
        heel_pt = [float(co[j, 0]), float(co[j, 1]), float(co[j, 2])]
    if ball:
        ball_gap = float(co[ball, 2].min()) - z0
    if toes:
        toe_gap = float(co[toes, 2].min()) - z0

meas = P4.measure(rig, FP.solve(rig, spec), spec)

# ---------------------------------------------------------------- 전두면 실측(02)
# 02번의 증거는 시상면이 아니라 **전두면**에 있다: 무릎 간격 · 무릎이 2번째 발가락 선(발볼 중심)에서
# 벗어난 양 · 안쪽 아치가 바닥에서 뜬 높이. 모두 포즈된 메시에서 직접 잰다(추정 아님).
KFR = {}
for _s, _sg in (("Left", 1.0), ("Right", -1.0)):
    _knee, _ank, _ball = POS[f"{_s}Leg"], POS[f"{_s}Foot"], POS[f"{_s}ToeBase"]
    _ids = group_verts(f"{_s}Foot") + group_verts(f"{_s}ToeBase", 0.5)
    _A = co[_ids]
    _y0 = float(_A[:, 1].min())
    _tip = _A[_A[:, 1] < _y0 + 0.014]                     # 발끝 앞단(발가락 끝 띠)
    _x0, _x1 = float(_A[:, 0].min()), float(_A[:, 0].max())
    _w = _x1 - _x0
    if _sg > 0:                                           # 왼발 = 안쪽이 -x
        _xa, _xb = _x0 + 0.10 * _w, _x0 + 0.40 * _w
    else:
        _xa, _xb = _x1 - 0.40 * _w, _x1 - 0.10 * _w
    _band = _A[(_A[:, 1] > float(_ank[1]) - 0.055) & (_A[:, 1] < float(_ank[1]) + 0.030)
              & (_A[:, 0] > _xa) & (_A[:, 0] < _xb)]
    KFR[_s] = dict(
        knee_x_mm=round(float(_knee[0]) * 1000, 1),
        ankle_x_mm=round(float(_ank[0]) * 1000, 1),
        ball_x_mm=round(float(_ball[0]) * 1000, 1),
        knee_pt=[round(float(x), 4) for x in _knee],
        ankle_pt=[round(float(x), 4) for x in _ank],
        ball_pt=[round(float(x), 4) for x in _ball],
        tip_x_mm=round(float(_tip[:, 0].mean()) * 1000, 1),
        tip_pt=[round(float(x), 4) for x in _tip.mean(0)],
        knee_over_ball_mm=round(_sg * (float(_knee[0]) - float(_ball[0])) * 1000, 1),
        knee_over_tip_mm=round(_sg * (float(_knee[0]) - float(_tip[:, 0].mean())) * 1000, 1),
        arch_mm=(None if not len(_band) else round(float(_band[:, 2].min()) * 1000, 1)),
        arch_pt=(None if not len(_band) else [round(float(x), 4) for x in _band[_band[:, 2].argmin()]]),
    )
KFR["knee_gap_mm"] = round(float(POS["LeftLeg"][0] - POS["RightLeg"][0]) * 1000, 1)
KFR["ankle_gap_mm"] = round(float(POS["LeftFoot"][0] - POS["RightFoot"][0]) * 1000, 1)
KFR["valgus_deg"] = round(float(spec.get("valgus", 0.0) or 0.0), 2)
KFR["femur_rot_deg"] = round(float(spec.get("femur_rot", 0.0) or 0.0), 2)
KFR["foot_roll_deg"] = round(float(spec.get("foot_roll", 0.0) or 0.0), 2)

# ---------------------------------------------------------------- 지지면 · CoM (공용 검증기)
def _gverts(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


_contact = co[co[:, 2] < 0.006]
_left = _contact[_contact[:, 0] > 0.0]
_right = _contact[_contact[:, 0] <= 0.0]
mode = spec.get("support_mode", "dual_foot")
if mode == "forefoot":
    GROUPS = {"left_forefoot": _left, "right_forefoot": _right}
    REF = "ball_center"
else:
    GROUPS = {"left_foot": _left, "right_foot": _right}
    REF = "mid_foot"

_hands, _feet = {}, {}
for _s in ("Left", "Right"):
    _ids = _gverts([f"{_s}Hand"] + F5.bone_names(_s))
    if _ids:
        _hands[_s] = co[_ids].mean(0)
    _ids = _gverts([f"{_s}Foot", f"{_s}ToeBase"])
    if _ids:
        _feet[_s] = co[_ids].mean(0)
_top = co[co[:, 2] > co[:, 2].max() - 0.015].mean(0)

COM = CV.evaluate(
    POS, GROUPS, mode=mode,
    hands=_hands, feet=_feet, head_top=_top,
    reference=REF, ap_tolerance_mm=float(spec.get("com_tol_mm", 30.0)),
    min_margin_mm=float(spec.get("com_min_margin_mm", 10.0)),
    load=spec.get("load"), body_mass_kg=float(spec.get("body_mass_kg", 75.0)),
)
print("COM", variant, tag, CV.summary_line(COM))

palm = {}
for s in ("Left", "Right"):
    pb = arm.pose.bones[f"{s}Hand"]
    rest = arm.data.bones[f"{s}Hand"].matrix_local.to_3x3()
    pose = pb.matrix.to_3x3()
    n = np.array([HD.N[0] * (1 if s == "Left" else -1), HD.N[1], HD.N[2]])
    palm[s] = [round(float(x), 2) for x in np.array(pose @ (rest.inverted() @ Vector(-n)))]

# ---------------------------------------------------------------- camera
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = samples
sc.cycles.use_denoising = os.environ.get("DENOISE", "1") == "1"
sc.cycles.device = "CPU"
sc.cycles.max_bounces = int(os.environ.get("BOUNCES", "4"))
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.render.image_settings.compression = 40
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.35

CAM = {}


def _basis(yaw, pitch):
    a, p = math.radians(yaw), math.radians(pitch)
    fwd = Vector((-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)))  # 카메라 → 대상
    right = Vector((math.sin(a), math.cos(a), 0.0))
    up = right.cross(fwd).normalized()
    return fwd, right, up


def fit_camera(pts, yaw, pitch, W, H, margin=0.12, dist=8.0, cam_dir=None, center_pts=None):
    """주어진 점들의 **카메라 평면 bbox 를 화면에 꽉 채우도록** 오쏘 카메라를 놓는다.

    foot 컷처럼 발목·발끝·정강이 하부가 한쪽으로 치우치거나 잘리는 문제를 없애는 공용 함수.
    """
    P = np.array([[p[0], p[1], p[2]] for p in pts], float)
    if cam_dir is None:
        fwd, right, up = _basis(yaw, pitch)
    else:
        fwd = (-Vector(tuple(cam_dir))).normalized()      # cam_dir = 대상→카메라
        right = fwd.cross(Vector((0, 0, 1)))
        if right.length < 1e-6:
            right = Vector((1, 0, 0))
        right.normalize()
        up = right.cross(fwd).normalized()
    r = np.array(right)
    u = np.array(up)
    x = P @ r
    y = P @ u
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    bw, bh = float(x.max() - x.min()), float(y.max() - y.min())
    m = max(0.02, margin)
    ortho = max(bw * max(W, H) / W, bh * max(W, H) / H) / (1.0 - 2 * m)
    # 중심: center_pts 가 있으면 그 중심(예: 발)을 화면 중앙에
    C = np.array(center_pts, float) if center_pts is not None else P
    c = C.mean(0)
    if center_pts is None:
        c = c + r * (cx - float(c @ r)) + u * (cy - float(c @ u))
    else:
        # bbox 는 프레임 안에 들어오도록, 화면 중앙은 center_pts 중심
        pass
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = float(ortho)
    cam_d.clip_start = 0.01
    cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(c)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=yaw, pitch=pitch, target=[float(v) for v in c],
               bbox=[round(bw, 3), round(bh, 3)], margin=m)
    return cam


def camera(ortho, tgt, yaw, pitch=7.0, dist=8.0):
    CAM.update(ortho=ortho, yaw=yaw, pitch=pitch, target=[float(x) for x in tgt])
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"; cam_d.ortho_scale = ortho; cam_d.clip_start = 0.01; cam_d.clip_end = 100
    c = bpy.data.objects.new("cam", cam_d)
    bpy.context.collection.objects.link(c)
    t = Vector(tgt)
    a, p = math.radians(yaw), math.radians(pitch)
    to_cam = Vector((math.cos(a) * math.cos(p), -math.sin(a) * math.cos(p), math.sin(p)))
    c.location = t + to_cam * dist
    c.rotation_euler = (t - c.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = c
    return c


RES = {"front": (900, 1400), "side": (900, 1350), "three": (1000, 1300),
       "foot": (840, 1050), "hand": (860, 860), "legs": (1100, 780)}
# 회귀 검수용 해상도 오버라이드(환경변수) — 기본값은 위 표 그대로
if os.environ.get("FC_W") and os.environ.get("FC_H"):
    RES = {k: (int(os.environ["FC_W"]), int(os.environ["FC_H"])) for k in RES}

if tag == "front":
    W, H = RES[tag]
    # 02번 주 뷰 = 정면. 전두면 판독을 위해 pitch 를 낮춘다(5°) — A/B 같은 프레임을 공유한다.
    fit_camera(co_ref[::37], 90.0, 5.0, W, H, margin=0.06)
elif tag == "side":
    W, H = RES[tag]
    fit_camera(co_ref[::37], float(os.environ.get("SIDE_YAW", 8.0)), 5.0, W, H, margin=0.055)
elif tag == "three":
    W, H = RES[tag]
    camera(1.70, (0.0, 0.5 * (ymin + ymax), top * 0.50), 52.0, pitch=10.0)
elif tag == "foot":
    W, H = RES[tag]
    # 왼발 1:1 — 발목·발끝·정강이 하부가 중앙에 여유 있게(공용 자동 프레이밍)
    # 반대쪽 발·손이 프레임에 끼어들지 않도록 왼다리 아래만 남긴다.
    fz = float(POS["LeftFoot"][2])
    keep_g = {idx[n] for n in ("LeftFoot", "LeftToeBase") if n in idx}
    shin_g = {idx[n] for n in ("LeftLeg", "LeftUpLeg") if n in idx}   # 무릎·허벅지까지 남겨 단면을 화면 밖으로
    keep_v = set()
    frame_v = set()
    foot_pts = []
    for v in me.vertices:
        w = {g.group: g.weight for g in v.groups}
        if any(w.get(g, 0) > 0.1 for g in keep_g):
            keep_v.add(v.index)
            frame_v.add(v.index)
            foot_pts.append(co[v.index])
        elif any(w.get(g, 0) > 0.1 for g in shin_g):
            keep_v.add(v.index)                      # 정강이는 끝까지 남겨 잘린 단면이 안 보이게
            if co[v.index][2] < fz + 0.06:
                frame_v.add(v.index)                 # 프레임은 발목 직상단까지만(발이 화면을 채우게)
    import bmesh as _bm2
    pts = co[sorted(frame_v)] if frame_v else co          # 삭제 전 좌표로 프레임 계산
    ctr = co[sorted(keep_g_pts)] if 'keep_g_pts' in dir() else None
    _b2 = _bm2.new(); _b2.from_mesh(me); _b2.verts.ensure_lookup_table()
    _del2 = [f for f in _b2.faces if not any(v.index in keep_v for v in f.verts)]
    _bm2.ops.delete(_b2, geom=_del2, context="FACES")
    _b2.to_mesh(me); _b2.free()
    me.update()
    bpy.context.view_layer.update()
    fit_camera(pts, 34.0, 6.0, W, H, margin=0.07, center_pts=foot_pts)
elif tag == "legs":
    # 무릎·발 확대(정면) — 팔을 지운다(정면에서 손이 무릎을 가린다). 다리+발+골반만 남기고
    # 무릎 y·z 를 화면 중앙에 두되 **양 발끝까지** 프레임에 넣는다(무릎-발끝 선을 눈으로 읽는 컷).
    W, H = RES[tag]
    keep = {idx[n] for n in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
                             "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
                             "Hips", "Spine02", "Spine01", "Spine") if n in idx}
    keep_v = {v.index for v in me.vertices
              if any(g.group in keep and g.weight > 0.05 for g in v.groups)}
    import bmesh as _bmk
    _bk = _bmk.new(); _bk.from_mesh(me); _bk.verts.ensure_lookup_table()
    _delk = [f for f in _bk.faces if not any(v.index in keep_v for v in f.verts)]
    _bmk.ops.delete(_bk, geom=_delk, context="FACES")
    _bk.to_mesh(me); _bk.free()
    me.update()
    bpy.context.view_layer.update()
    hips_z = float(POS["Hips"][2])
    sel = [i for i in keep_v if co[i][2] < hips_z + 0.02]      # 삭제 전 좌표로 프레임 계산
    fit_camera(co[sel], 90.0, 3.0, W, H, margin=0.05)
elif tag == "hand":
    W, H = RES[tag]
    side = "Left"
    keep = {idx[n] for n in ("LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand") if n in idx}
    keep |= {idx[n] for n in F5.bone_names(side) if n in idx}   # 손가락 본 정점도 유지
    keep_v = {v.index for v in me.vertices if any(g.group in keep and g.weight > 0.05 for g in v.groups)}
    mx = None
    import bmesh as _bm
    _b = _bm.new(); _b.from_mesh(me); _b.verts.ensure_lookup_table()
    _del = [f for f in _b.faces if not any(v.index in keep_v for v in f.verts)]
    _bm.ops.delete(_b, geom=_del, context="FACES")
    _b.to_mesh(me); _b.free()
    me.update()
    bpy.context.view_layer.update()
    co = all_co()
    pb = arm.pose.bones[f"{side}Hand"]
    rest = arm.data.bones[f"{side}Hand"].matrix_local.to_3x3()
    pose = pb.matrix.to_3x3()

    def to_pose(v):
        return np.array(pose @ (rest.inverted() @ Vector(v)))

    fr = F5.load(arm)
    if side in fr:
        N = np.array(fr[side]["N"]); F = np.array(fr[side]["F"])
    else:
        N = HD.N.copy(); F = HD.F.copy()
    Wd = np.cross(F, N)
    _gi = {g.name: g.index for g in mesh.vertex_groups}
    _pre = "L" if side == "Left" else "R"
    _side_g = {_gi[f"{side}Hand"]} | {_gi[n] for n in F5.bone_names(side) if n in _gi}
    ids = [v.index for v in me.vertices
           if any(g.group in _side_g and g.weight > 0.05 for g in v.groups)]
    hand_c = co[ids].mean(0)
    # 손 등쪽 3/4 뷰 — 팔 각도가 바뀌면 손의 방향도 바뀌므로 카메라를 **손 자신의 축**에서 잡는다
    # (고정 방향을 쓰면 손바닥·손목 끝에서 보게 되어 엄지가 가려진다).
    sg = 1 if side == "Left" else -1
    n_local = np.array([HD.N[0] * sg, HD.N[1], HD.N[2]])
    dorsal = np.array(to_pose(n_local))                       # 손등 방향(월드)
    fing = np.array(POS[f"{side}Hand"]) - np.array(POS[f"{side}ForeArm"])
    fing = fing / max(np.linalg.norm(fing), 1e-9)
    # 카메라는 **손가락 축에 수직인 손등 쪽**에서 잡는다. 축 방향으로 비스듬히 두면 손가락이
    # 앞뒤로 겹쳐 엄지·손끝 판독이 안 된다(v7 1차 손 컷 결함).
    perp = dorsal - float(dorsal @ fing) * fing
    perp = perp / max(np.linalg.norm(perp), 1e-9)
    # 손가락 축에 수직인 손등 방향(perp)을 축으로 -30° 틀면 손가락 4개가 벌어지고 엄지가 분리돼 보인다
    # (0°: 손가락이 겹쳐 보임, +60°: 손날, -60°: 납작하게 눌림 — 실측 비교 후 -30° 고정)
    _r = math.radians(-30.0)
    d = perp * math.cos(_r) + np.cross(fing, perp) * math.sin(_r) * sg
    d = d / np.linalg.norm(d)
    # 손 영역 bbox 자동 프레임(1:1) — 손끝·손목이 잘리지 않게
    fit_camera(co[ids], 0.0, 0.0, W, H, margin=0.07, dist=3.0, cam_dir=d)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
# --- 공용 장비 hl 투과 (민무늬 페이스·비니·쇼츠가 블렌드에 구워져 있으면 자동) ---
try:
    import mannequin_gear as _MG
    _gear_hl = _MG.finalize_gear(mesh)      # 포즈 몸에 쇼츠 기하 고정 + hl 투과
    if _gear_hl:
        print("GEAR_HL", _gear_hl)
except Exception as _e:                     # 장비 미탑재 블렌드에서도 렌더는 계속된다
    print("GEAR_HL skipped:", _e)
bpy.ops.render.render(write_still=True)

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM,
           heel_mm=None if heel_gap is None else round(heel_gap * 1000, 1),
           ball_mm=None if ball_gap is None else round(ball_gap * 1000, 1),
           toe_mm=None if toe_gap is None else round(toe_gap * 1000, 1),
           heel_pt=None if heel_pt is None else [round(x, 4) for x in heel_pt],
           ground_mm=round(z0 * 1000, 1), top_mm=round(top * 1000, 1),
           meas=meas, palm=palm, com=COM, kfrontal=KFR,
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items() if k in (
               "Hips", "Spine", "neck", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
               "RightUpLeg", "RightLeg", "RightFoot", "LeftArm", "LeftForeArm", "LeftHand",
               "RightArm", "RightForeArm", "RightHand", "Head")})
with open(f"{HERE}/_manifest8.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print("REC", json.dumps({k: rec[k] for k in ("variant", "tag", "heel_mm", "ball_mm", "toe_mm", "meas", "palm")}, ensure_ascii=False))
