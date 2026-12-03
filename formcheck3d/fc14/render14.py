"""render14 — 14번 풀업 컷 렌더 (매달림 · 바 · 매트 그레이 마네킹).

    blender -b --factory-startup -noaudio -P fc14/render14.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: three | front | hand | side
  three = 3/4 전신 상반신(골반~머리~바) — 광배·이두 발광이 함께 보이는 각
  front = 턱–바 분리 확인용 정면(검수 시트 보조)
  hand  = 손–봉 그립 클로즈업
바는 equipment.PullupBar 규격(Ø32 · 높이 2400 · 폭 1200)으로 세운다. 축은 월드 y=spec.bar_y.
카메라 yaw/pitch 는 환경변수 CAM_YAW · CAM_PITCH 로 바꿔가며 고른다(기본값이 납품 각).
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
BAR = np.array([0.0, float(spec.get("bar_y", 0.0)), float(spec.get("bar_z_m", 2.40))])
bar = EQ.PullupBar("standard")
prim = bar.mesh_primitives()[0]
steel = bpy.data.materials.new("steel")
steel.use_nodes = True
bs = steel.node_tree.nodes["Principled BSDF"]
bs.inputs["Base Color"].default_value = (0.42, 0.44, 0.47, 1)
bs.inputs["Metallic"].default_value = 1.0
bs.inputs["Roughness"].default_value = 0.35
bpy.ops.mesh.primitive_cylinder_add(radius=prim["radius_m"], depth=prim["length_m"],
                                    location=(float(BAR[0]), float(BAR[1]), float(BAR[2])),
                                    rotation=(0, math.pi / 2, 0))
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
head_i = vgroup(["Head"], thr=0.5)
chin_z = float(co[head_i][:, 2].min())
R_BAR = float(prim["radius_m"])


def axis_dist(P):
    """바 축(Along X)까지의 거리 — YZ 평면 거리."""
    return np.sqrt((P[:, 1] - BAR[1]) ** 2 + (P[:, 2] - BAR[2]) ** 2)


HAND = {}
for s in ("Left", "Right"):
    hid = vgroup([f"{s}Hand"] + [f"{s[0]}_{f}_{k}" for f in ("index", "middle", "ring", "pinky")
                                 for k in (1, 2, 3)] + [f"{s[0]}_thumb_meta",
                                                        f"{s[0]}_thumb_prox", f"{s[0]}_thumb_dist"])
    P = co[hid]
    d = axis_dist(P)
    HAND[s] = dict(n=len(hid), min_r_mm=round(float(d.min()) * 1000, 1),
                   contact_mm=round((float(d.min()) - R_BAR) * 1000, 1),
                   inside=int((d < R_BAR).sum()),
                   around=int((d < R_BAR + 0.008).sum()),
                   x_mm=round(float(np.mean(P[:, 0])) * 1000, 1))
TOE = {s: round(float(np.asarray(POS[f"{s}ToeBase"], float)[2]) * 1000, 1) for s in ("Left", "Right")}
MEAS = P4.measure(rig, D, spec)
# 얼굴–바 여유: 바 높이 ±60 mm 안의 머리 정점 중 바 축에서 가장 가까운 거리 − 반지름
_band = (co[head_i][:, 2] > BAR[2] - 0.09) & (co[head_i][:, 2] < BAR[2] + 0.09)
_face = co[head_i][_band]
face_gap = round((float(axis_dist(_face).min()) - R_BAR) * 1000, 1) if len(_face) else None
_bar_hit = int((axis_dist(co[head_i]) < R_BAR).sum()) if len(head_i) else -1

MESH = dict(chin_z_mm=round(chin_z * 1000, 1),
            chin_to_bar_mm=round((chin_z - BAR[2]) * 1000, 1),
            elbow_flexion=round(float(MEAS["Left"]["elbow_flexion"]), 1),
            shoulder_z_mm=round(0.5 * (float(POS["LeftArm"][2]) + float(POS["RightArm"][2])) * 1000, 1),
            shoulder_to_bar_mm=round((0.5 * (float(POS["LeftArm"][2]) + float(POS["RightArm"][2])) - BAR[2]) * 1000, 1),
            torso=round(float(MEAS["torso_incline"]), 1),
            grip_width_mm=round(float(abs(np.mean(co[vgroup(['LeftHand'], 0.5)][:, 0])
                                          - np.mean(co[vgroup(['RightHand'], 0.5)][:, 0]))) * 1000, 1),
            bar_contact_mm=round(0.5 * (HAND["Left"]["contact_mm"] + HAND["Right"]["contact_mm"]), 1),
            bar_penetration_mm=round(max(0.0, -min(HAND["Left"]["contact_mm"], HAND["Right"]["contact_mm"])), 2),
            bar_penetration_n=max(HAND["Left"]["inside"], HAND["Right"]["inside"]),
            face_bar_gap_mm=face_gap, head_bar_penetration_n=_bar_hit,
            hand=HAND, toe_z_mm=TOE,
            foot_clearance_mm=min(float(POS["LeftToeBase"][2]), float(POS["RightToeBase"][2])) * 1000.0,
            bar=dict(x_mm=round(float(BAR[0]) * 1000, 1), y_mm=round(float(BAR[1]) * 1000, 1),
                     z_mm=round(float(BAR[2]) * 1000, 1), dia_mm=bar.p["dia_mm"], width_mm=bar.p["width_mm"]))
QCM = QC.pullup_checks(MESH, intent=("below" if str(variant).endswith("A") else "over"))
# 메시 기준 추가 판정 — 손가락이 봉을 뚫었는지 · 바가 얼굴을 지나가는지
QCM += [
    dict(name="손-봉 관통(메시 ≤ 3 mm)", value=MESH["bar_penetration_mm"], limit="<= 3",
         level="PASS" if MESH["bar_penetration_mm"] <= 3.0 else "FAIL",
         ok=bool(MESH["bar_penetration_mm"] <= 3.0), group="그립", unit="mm"),
    dict(name="손-봉 접촉(메시)", value=MESH["bar_contact_mm"], limit="[-3, 4]",
         level="PASS" if -3.0 <= MESH["bar_contact_mm"] <= 4.0 else "FAIL",
         ok=bool(-3.0 <= MESH["bar_contact_mm"] <= 4.0), group="그립", unit="mm"),
    dict(name="바-얼굴 여유(메시)", value=MESH["face_bar_gap_mm"], limit=">= 25",
         level="PASS" if (MESH["face_bar_gap_mm"] or 0) >= 25.0 else "FAIL",
         ok=bool((MESH["face_bar_gap_mm"] or 0) >= 25.0), group="자연자세", unit="mm"),
]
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


RES = {"three": (700, 1000), "front": (620, 1000), "hand": (900, 700), "side": (480, 1000),
       "grip": (1000, 300)}
BARX = float(bar.p["width_mm"]) / 2000.0
if tag == "three":
    W, H = RES[tag]
    yaw = float(os.environ.get("CAM_YAW", "-46"))
    pitch = float(os.environ.get("CAM_PITCH", "3"))
    # 상반신 전체 — 골반(힙) ~ 머리끝 ~ 바 양끝 ~ 팔꿈치 ~ 광배. 카메라가 다 담는다.
    pts = [np.asarray(POS[b], float) for b in ("Head", "neck", "Hips", "Spine", "LeftArm", "RightArm",
                                               "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
                                               "LeftLeg")]
    pts += [co[i] for i in vgroup(["Head"], 0.5)[::7]]
    pts += [co[i] for i in vgroup(["LeftHand", "RightHand"], 0.5)[::5]]
    pts += [co[i] for i in vgroup(["L_index_1", "L_index_2", "L_index_3", "L_middle_3",
                                   "R_index_1", "R_index_2", "R_index_3", "R_middle_3"], 0.4)[::3]]
    pts += [co[i] for i in vgroup(["CORE"], 0.4)[::30]]
    pts += [co[i] for i in vgroup(["LATS"], 0.5)[::40]]
    pts += [co[i] for i in vgroup(["GLUTES"], 0.5)[::60]]
    pts += [np.array([-BARX, BAR[1], BAR[2]]), np.array([BARX, BAR[1], BAR[2]])]
    # 머리 위 여유 — 모자(gear)는 카메라 fit 뒤에 붙어서 정점으로 못 잡는다.
    pts += [np.array([0.0, float(POS["Head"][1]), float(POS["Head"][2]) + 0.19])]
    # 허벅지 아래에서 끊지 않도록 무릎 높이까지 — '골반~머리~바'가 다 들어온다.
    pts += [np.asarray(POS["LeftLeg"], float), np.asarray(POS["RightLeg"], float)]
    # 카메라는 **두 변형 공통** — A·B 를 나란히 놓고 몸 높이만 다르게 보여야 '단일변수'가 읽힌다.
    # 다른 변형의 포즈(본 위치)만 따로 풀어 같은 프레임에 넣는다.
    for vid2 in [k for k in json.load(open(specs_path)).keys() if k != variant]:
        sp2 = dict(json.load(open(specs_path))[vid2]["spec"])
        stub = SK._RigStub(sk.head)
        p2 = stub.apply(P4.solve(stub, sp2))
        sh2 = np.asarray(sp2.get("_shift", [0, 0, 0]), float)
        p2 = {k: np.asarray(v, float) + sh2 for k, v in p2.items()}
        pts += [p2["Head"], p2["Hips"], p2["LeftHand"], p2["RightHand"], p2["LeftLeg"]]
        pts += [np.array([0.0, float(p2["Head"][1]), float(p2["Head"][2]) + 0.19])]
    fit_camera(pts, yaw, pitch, W, H, margin=0.03)
elif tag == "front":
    W, H = RES[tag]
    yaw = float(os.environ.get("CAM_YAW", "90"))
    pitch = float(os.environ.get("CAM_PITCH", "2"))
    pts = [np.asarray(POS[b], float) for b in ("Head", "Hips", "LeftHand", "RightHand")]
    pts += [co[i] for i in vgroup(["Head"], 0.5)[::7]]
    pts += [np.array([-BARX, BAR[1], BAR[2]]), np.array([BARX, BAR[1], BAR[2]])]
    fit_camera(pts, yaw, pitch, W, H, margin=0.04)
elif tag == "hand":
    W, H = RES[tag]
    yaw = float(os.environ.get("CAM_YAW", "-30"))
    pitch = float(os.environ.get("CAM_PITCH", "8"))
    hid = vgroup(["LeftHand"] + [f"L_{f}_{k}" for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
                 + ["L_thumb_meta", "L_thumb_prox", "L_thumb_dist"])
    P = co[hid]
    pts2 = list(P[::2]) + [np.array([BAR[0] + 0.02, BAR[1], BAR[2]]), np.array([BAR[0] - 0.22, BAR[1], BAR[2]])]
    fit_camera(pts2, yaw, pitch, W, H, margin=0.06)
elif tag == "grip":
    # 카드 하단 띠(가로) — 손등 쪽에서 봉과 손가락 감쌈을 크게.
    W, H = RES[tag]
    yaw = float(os.environ.get("CAM_YAW", "-22"))
    pitch = float(os.environ.get("CAM_PITCH", "14"))
    hid = vgroup(["LeftHand"] + [f"L_{f}_{k}" for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
                 + ["L_thumb_meta", "L_thumb_prox", "L_thumb_dist"])
    P = co[hid]
    pts2 = list(P[::3]) + [np.array([BAR[0] + 0.11, BAR[1], BAR[2]]), np.array([BAR[0] - 0.21, BAR[1], BAR[2]])]
    fit_camera(pts2, yaw, pitch, W, H, margin=0.05)
elif tag == "side":
    # 측면(바 축을 따라 보는 각) — 턱–바 분리와 바-얼굴 여유를 그대로 보여주는 검수 컷.
    W, H = RES[tag]
    yaw = float(os.environ.get("CAM_YAW", "6"))
    pitch = float(os.environ.get("CAM_PITCH", "2"))
    pts = [np.asarray(POS[b], float) for b in ("Head", "neck", "Hips", "Spine", "LeftArm", "LeftForeArm",
                                               "LeftHand", "LeftLeg", "RightLeg")]
    pts += [co[i] for i in vgroup(["Head", "CORE"], 0.5)[::12]]
    pts += [co[i] for i in vgroup(["LATS"], 0.5)[::40]]
    pts += [co[i] for i in vgroup(["LeftHand"], 0.5)[::6]]
    pts += [co[i] for i in vgroup(["L_index_1", "L_index_2", "L_index_3"], 0.4)[::3]]
    pts += [np.array([BAR[0], BAR[1], BAR[2]]), np.array([0.0, float(POS["Head"][1]), float(POS["Head"][2]) + 0.19])]
    for vid2 in [k for k in json.load(open(specs_path)).keys() if k != variant]:
        sp2 = dict(json.load(open(specs_path))[vid2]["spec"])
        stub = SK._RigStub(sk.head)
        p2 = stub.apply(P4.solve(stub, sp2))
        sh2 = np.asarray(sp2.get("_shift", [0, 0, 0]), float)
        p2 = {k: np.asarray(v, float) + sh2 for k, v in p2.items()}
        pts += [p2["Head"], p2["Hips"], p2["LeftHand"], p2["LeftLeg"]]
    fit_camera(pts, yaw, pitch, W, H, margin=0.03)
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
                             face_gap=MESH["face_bar_gap_mm"], pen=MESH["bar_penetration_mm"],
                             qc=dict(verdict=QV, fails=QF, warnings=QW)), ensure_ascii=False))
