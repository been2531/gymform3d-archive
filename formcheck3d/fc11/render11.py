"""render11 — 11번 pushup 컷 렌더 (공용 ProneGeometry · 바닥 손 접지 · 스튜디오).

    blender -b --factory-startup -noaudio -P render11.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: side | three | front | hip | hand
포즈는 specs_06.json 의 프리셋(shared/balance.ProneGeometry 가 푼 root pitch/shift)을 그대로 적용한다.
v2: 손가락은 **본(finger_rig5 프리셋 + finger_scale)** 으로 굽고(손 메시 변형장 아님),
    렌더 뒤 **메시로** 손바닥·손가락 접지를 재 `qc.prone_checks` 게이트를 다시 태운다.
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = "/workspace/work/avsb/fc11"
sys.path.insert(0, HERE)
sys.path.insert(0, "/workspace/work/avsb/shared")
sys.path.insert(0, "/workspace/work/avsb/fc01")
import pose_bl as PB
import pose_v4 as P4
import spine as SP
import skeleton as SK
import com_validator as CV
import body_material as BM
import lighting as LT
import balance as BAL
import qc as QC
import grip as GR

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 16
frame_variant = argv[5] if len(argv) > 5 else "11B"

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)

BODY_TONE = os.environ.get("BODY_TONE", BM.DEFAULT)
TONE = BM.apply(preset=BODY_TONE)

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data

# 컴프레션 쇼츠 및 페이스 마스크 적용 (FC_CLOTHING)
CLOTHING_PRESET = os.environ.get("FC_CLOTHING", "none")
if CLOTHING_PRESET != "none":
    sys.path.insert(0, "/workspace/work/avsb/tools")
    import clothing_assets as CA
    shorts = CA.create_compression_shorts(mesh, waist_z=105.5, thigh_z=71.0)
    if os.environ.get("FC_FACE", "on") != "off":
        visor = CA.create_face_visor(mesh, z_bottom=164.0, z_top=174.0)
    print("CLOTHING ASSETS CREATED: shorts & visor")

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
# v4: 접지 판정도 **푸시업** 기하로 — ProneGeometry(아래팔 접지)로 재면 발끝 접지값이
#     toe_h 22 mm 기준으로 나와 메시와 어긋난다(73.7−22 = 51.5 mm 로 찍혔다).
geo = BAL.PushupGeometry(sk)
geo.toe_flat_h_m = float(spec.get("toe_h_m", geo.TOE_FLAT_H_M))


def pose_of(sp):
    rig2 = P4.make_rig(arm)
    D = P4.solve(rig2, sp)
    D = SP.apply(D, sp["torso"], profile=sp.get("profile", "neutral"))
    D = P4.apply_root(D, float(sp["root_pitch"]), toe_follow=not bool(sp.get("toe_flat", False)))
    sh = np.asarray(sp.get("_shift", [0, 0, 0]), float)
    rig2.apply(D, root_shift=sh)
    bpy.context.view_layer.update()
    return D, rig2


def all_co():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    co = np.array([mw @ v.co for v in m2.vertices])
    ev.to_mesh_clear()
    return co


D, rig = pose_of(spec)
co = all_co()
POS = {k: np.asarray(v, float) for k, v in rig.pos.items()}

# ---------------------------------------------------------------- 바닥(매트 그레이)
mat = bpy.data.materials.new("mat_floor")
mat.use_nodes = True
b = mat.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1)
b.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0, 0, 0))
floor = bpy.context.object
floor.name = "floor"
floor.data.materials.append(mat)

# ---------------------------------------------------------------- 실측
pad_h = 0.0
c = geo.contacts(POS)
body_line = geo.body_line_deg(POS)
body_std = geo.body_line_std(pos=POS)


def region(names):
    ids = vgroup(names)
    if not ids:
        return dict(n=0)
    P = co[ids]
    z = P[:, 2]
    return dict(n=len(ids), zmin=round(float(z.min()), 4),
                c=[round(float(x), 4) for x in P[z <= np.percentile(z, 2)].mean(0)])


MESH = dict(glute=region(["GLUTES"]), core=region(["CORE", "RECTUS_ABDOMINIS"]),
            erector=region(["ERECTOR_SPINAE"]), head=region(["Head"]),
            left_hand=region(["LeftHand"]), left_toe=region(["LeftToeBase"]))
MESH["body_line_deg"] = body_line
MESH["body_line_std"] = body_std
MESH["hip_height_mm"] = round(float((0.5 * (POS["LeftUpLeg"][2] + POS["RightUpLeg"][2]) - pad_h) * 1000), 1)
MESH["contacts_mm"] = {k: float(v) for k, v in c["gaps_mm"].items()}

# ---- 손: 메시로 접지 실측(손바닥 = 손목 75 mm 이내, 손가락 = 손가락 본 가중)
gr = GR.HandRig()
HAND = {}
for s in ("Left", "Right"):
    hid = vgroup([f"{s}Hand"], thr=0.5)
    P = co[hid]
    wrist = np.asarray(POS[f"{s}Hand"], float)
    d = np.linalg.norm(P - wrist, axis=1)
    palm = P[d < 0.075]
    per = {}
    for f in ("index", "middle", "ring", "pinky", "thumb"):
        pre = "L_" if s == "Left" else "R_"
        names = ([f"{pre}{f}_{k}" for k in (1, 2, 3)] if f != "thumb"
                 else [f"{pre}thumb_meta", f"{pre}thumb_prox", f"{pre}thumb_dist"])
        ids = vgroup(names, thr=0.3)
        per[f] = round(float(co[ids][:, 2].min()) * 1000, 1) if ids else None
    four = [v for k, v in per.items() if k != "thumb" and v is not None]
    HAND[s] = dict(palm_min_mm=round(float(palm[:, 2].min()) * 1000, 1),
                   palm_contact_mm2=int((palm[:, 2] < 0.002).sum()),
                   fingers=per,
                   finger_gap_mm=round(min(four), 1) if four else None,
                   finger_penetration_mm=round(max(0.0, -min(four)), 1) if four else None,
                   thumb_min_mm=per.get("thumb"),
                   hand_min_mm=round(float(P[:, 2].min()) * 1000, 1),
                   wrist_z_mm=round(float(wrist[2]) * 1000, 1))
    # 손허리(검지·새끼 MCP) 수평 — 본 위치로
    hd = np.asarray(D[f"{s}Hand"], float)
    j = GR.finger_joints(gr, s, wrist, hd, preset=spec.get("fingers", "floor_flat"),
                         scale=spec.get("finger_scale", 1.0))
    a, b2 = j["index"][0], j["pinky"][0]
    w = float(np.linalg.norm(a - b2)) + 1e-12
    HAND[s]["knuckle_tilt_deg"] = round(float(np.degrees(np.arcsin((float(a[2]) - float(b2[2])) / w))), 1)
    HAND[s]["palm_gap_mm"] = HAND[s]["palm_min_mm"]

# ---- 발: 메시로 접지 실측 — 발가락(ToeBase)·발날(Foot)·뒤꿈치(발목 뒤)를 따로 잰다.
#      v2 부터 발가락이 바닥에 평평하게 눕는다(종전에는 발등이 꺾여 발끝이 53 mm 파묻혔다).
FOOT = {}
for s in ("Left", "Right"):
    fid = vgroup([f"{s}Foot", f"{s}ToeBase"], thr=0.3)
    tid = vgroup([f"{s}ToeBase"], thr=0.3)
    P = co[fid]
    ank = np.asarray(POS[f"{s}Foot"], float)
    toe = np.asarray(POS[f"{s}ToeBase"], float)
    # v3: 발가락이 **몸 바깥**(발끝 방향)을 향하도록 바로잡았다 — 종전 측정은 발가락이 머리 쪽을
    # 향하던 시절 값이라 앞뒤가 뒤바뀌어 있었다(뒤꿈치 자리에 발볼을, 발볼 자리에 뒤꿈치를 쟀다).
    # 이제 발끝 방향 부호를 먼저 구해 그 방향으로 발볼/뒤꿈치를 나눈다.
    fwd = 1.0 if (float(toe[1]) - float(ank[1])) >= 0.0 else -1.0
    rel = (P[:, 1] - ank[1]) * fwd
    # v4: 접지는 **발끝 살**이다(toe_ext 30°) — 발볼(중족골 머리)은 Seedman 기준으로 뜬다.
    #      발볼은 ToeBase 를 뺀 Foot 그룹에서만 잰다(종전엔 발가락이 섞여 늘 0 이었다).
    Pf = co[vgroup([f"{s}Foot"], thr=0.3)]
    relf = (Pf[:, 1] - ank[1]) * fwd
    ball = Pf[relf > 0.020]                      # 발목 앞 20 mm 밖 = 발볼
    heel = P[rel < -0.015]                       # 발목 뒤 15 mm 밖 = 뒤꿈치
    sole = P[P[:, 2] < np.percentile(P[:, 2], 6)]
    fy = float(sole[:, 1].mean())
    heel_v = heel[:, 2].min() * 1000.0 if len(heel) else None
    FOOT[s] = dict(toe_gap_mm=round(float(co[tid][:, 2].min()) * 1000, 1) if tid else None,
                   ball_gap_mm=round(float(ball[:, 2].min()) * 1000, 1) if len(ball) else None,
                   heel_lift_mm=round(float(heel_v), 1) if heel_v is not None else None,
                   foot_pitch_deg=round(float(np.degrees(np.arctan2(ank[2] - toe[2],
                                                                   abs(float(ank[1] - toe[1])) + 1e-9))), 1),
                   ankle_z_mm=round(float(ank[2]) * 1000, 1), toe_z_mm=round(float(toe[2]) * 1000, 1),
                   sole_y_mm=round(fy * 1000, 1))

# ---- QC(메시 기준) — solve 의 모델 게이트를 렌더 실측으로 다시 태운다
SPM = SP.measure(POS, spec["torso"])
S_ = 0.5 * (POS["LeftArm"] + POS["RightArm"])
T_ = 0.5 * (POS["LeftToeBase"] + POS["RightToeBase"])
H_ = 0.5 * (POS["LeftUpLeg"] + POS["RightUpLeg"])
aa = np.array([S_[1], S_[2]]); bb = np.array([T_[1], T_[2]]); hh = np.array([H_[1], H_[2]])
uu = (bb - aa) / np.linalg.norm(bb - aa)
nn = np.array([-uu[1], uu[0]])
if nn[1] < 0:
    nn = -nn
# 손목 폄 = 사슬이 준 손목 각(손 축을 월드 수평에 놓는 값) — PushupGeometry 가 pitch 로 푼다
wrist_ext = round(float(spec.get("wrist", 0.0)), 1)
MEAS = dict(
    body_line_std=body_std, hip_offset_mm=round(float((hh - aa) @ nn) * 1000.0, 1),
    hip_height_mm=MESH["hip_height_mm"], contacts={"gaps_mm": c["gaps_mm"]},
    n_in_contact=c["n_in_contact"],
    elbow_flexion=round(float(P4.measure(rig, D, spec)["Left"]["elbow_flexion"]), 1),
    wrist_extension_deg=wrist_ext,
    hand_shoulder_dy_mm=round(float(POS["LeftHand"][1] - S_[1]) * 1000.0, 1),
    knee_flexion=float(SP_.get(variant, {}).get("measured", {}).get("knee_flexion", 0.0)),
    spine=SPM,
    hand=dict(palm_gap_mm=HAND["Left"]["palm_gap_mm"], finger_gap_mm=HAND["Left"]["finger_gap_mm"],
              finger_penetration_mm=HAND["Left"]["finger_penetration_mm"],
              knuckle_tilt_deg=HAND["Left"]["knuckle_tilt_deg"],
              thumb_gap_mm=HAND["Left"]["thumb_min_mm"]),
    foot=dict(toe_gap_mm=FOOT["Left"]["toe_gap_mm"], ball_gap_mm=FOOT["Left"]["ball_gap_mm"],
              heel_lift_mm=FOOT["Left"]["heel_lift_mm"], foot_pitch_deg=FOOT["Left"]["foot_pitch_deg"]),
    com=dict(margin_mm=float(geo.evaluate(spec)["margin_mm"])),
)
# 발끝으로 딛는 자세(toe_ext>0)는 발볼이 뜨는 것이 정상이다 — 발볼 밴드를 참고용으로 넓힌다.
_LIM = {"ball_gap": (-10.0, 90.0)} if float(spec.get("toe_ext", 0.0)) else None
QCM = QC.pushup_checks(MEAS, spec=spec, intent=("hip_sag" if variant.endswith("A") else "straight"),
                       limits=_LIM)
QV, QF, QW = QC.prone_verdict(QCM)
MESH["hand"] = HAND
MESH["foot"] = FOOT
MESH["qc"] = dict(verdict=QV, fails=QF, warnings=QW,
                  checks=[{k: ch[k] for k in ("name", "value", "limit", "level", "group")} for ch in QCM])

# ---------------------------------------------------------------- 카메라/렌더
sc = bpy.context.scene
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
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"; cam_d.ortho_scale = float(ortho)
    cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(cc)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=float(yaw), pitch=float(pitch),
               target=[float(v) for v in cc])
    return cam


RES = {"side": (1240, 720), "three": (940, 860), "front": (820, 760), "hip": (960, 700),
       "hand": (900, 620), "foot": (900, 620)}
_side_res = os.environ.get("FC_RES_SIDE", "")     # "WxH" — 이 환경의 data limit(2 GB)에서
if "x" in _side_res:                              # OIDN 이 OOM 나면 1080x630 으로 낮춰 쓴다
    _w, _h = (int(x) for x in _side_res.lower().split("x"))
    RES["side"] = (_w, _h)
pts = [p for p in co[::9]]
# 복장(민무늬 두부·비니)은 char1 과 다른 오브젝트 — 바운딩 박스를 프레임에 넣지 않으면
# 머리·비니가 잘린다(플랭크 리그에서 실측).
for _o in bpy.data.objects:
    if _o.type != "MESH" or _o is mesh or _o.name.startswith(("mat_floor", "studio_floor", "floor")):
        continue
    _mw = _o.matrix_world
    pts += [tuple(_mw @ Vector(c)) for c in _o.bound_box]
if tag == "side":
    W, H = RES[tag]
    # 바닥(z=0) 점을 프레임에 넣는다 — 매트 면이 아래까지 채워지고 몸이 그 위에 놓인다
    ys = [float(p[1]) for p in pts]
    fp = [(0.0, y, 0.0) for y in np.linspace(min(ys), max(ys), 12)]
    fit_camera(list(pts) + fp, 2.0, 7.0, W, H, margin=0.04)
elif tag == "three":
    W, H = RES[tag]
    fit_camera(pts, 48.0, 12.0, W, H, margin=0.05)
elif tag == "front":
    W, H = RES[tag]
    fit_camera(pts, 88.0, 4.0, W, H, margin=0.05)
elif tag == "hip":
    W, H = RES[tag]
    ctr = np.asarray(POS["Hips"], float) + np.array([0.0, 0.0, 0.0])
    fit_camera([p for p in co[::5] if abs(p[1] - ctr[1]) < 0.35], 6.0, 2.0, W, H, margin=0.05,
               center=ctr)
elif tag == "hand":
    # 1:1 증거 — 손바닥·손가락이 매트에 닿는 자리(왼손)
    W, H = RES[tag]
    hid = vgroup(["LeftHand"] + [f"L_{f}_{k}" for f in ("index", "middle", "ring", "pinky")
                                 for k in (1, 2, 3)] + ["L_thumb_meta", "L_thumb_prox", "L_thumb_dist"])
    P = co[hid]
    wrist = np.asarray(POS["LeftHand"], float)
    el = np.asarray(POS["LeftForeArm"], float)
    u = (wrist - el) / (np.linalg.norm(wrist - el) + 1e-12)
    pts2 = list(P[::2]) + [wrist - u * 0.12, wrist - u * 0.26]
    pts2 += [np.array([p[0], p[1], 0.0]) for p in pts2[:30]]
    fit_camera(pts2, 52.0, 22.0, W, H, margin=0.06)
elif tag == "foot":
    # 1:1 증거 — 발끝이 몸 바깥으로 눕고 발볼이 바닥에, 뒤꿈치가 서는 자리(왼발).
    # v3: 발끝이 머리 쪽이 아니라 **몸 바깥**을 향하므로 정측면(0°)은 발등이 정면으로 겹쳐
    #   '주먹'처럼 읽힌다 → 발바깥 28°·12° 높이에서 발끝·발볼·뒤꿈치가 한 화면에 들어오게 본다.
    W, H = RES[tag]
    fid = vgroup(["LeftFoot", "LeftToeBase"])
    P = co[fid]
    pts2 = list(P) + [np.array([p[0], p[1], 0.0]) for p in P[::6]]
    fit_camera(pts2, 0.0, 6.0, W, H, margin=0.09)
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

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM, mesh=MESH, meas=MEAS,
           qc=MESH["qc"],
           spec={k: v for k, v in spec.items()
                 if isinstance(v, (int, float, str, list, dict))},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine", "neck", "Head", "LeftArm", "LeftForeArm",
                            "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase")})
with open(os.environ.get("FC_MANIFEST", f"{HERE}/_manifest_{variant}.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps(dict(variant=variant, tag=tag, line=body_std,
                             hip=MESH["hip_height_mm"], contacts=MESH["contacts_mm"],
                             hand={k: HAND["Left"][k] for k in ("palm_min_mm", "finger_gap_mm",
                                                               "thumb_min_mm", "knuckle_tilt_deg")},
                             qc=dict(verdict=QV, fails=QF, warnings=QW)),
                       ensure_ascii=False))
