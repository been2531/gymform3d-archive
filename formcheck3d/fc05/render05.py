"""render05 — 05번 overhead_press 컷 렌더 (공용 척추·기구·그립·CoM 모듈).

    blender -b --factory-startup -noaudio -P render05.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

03 render03.py 에서 파생 — 차이: 바가 **손에 들려** 있다(bar_mode="hold").

tag: side | three | front | lumbar | hand | bar
frame_variant: 카메라 프레임을 맞출 기준 변형(기본 03B) — A/B 가 같은 화면을 공유한다.
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = _HERE
FC03 = os.path.join(_ROOT, "fc03")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(_ROOT, "shared"))
sys.path.insert(0, os.path.join(_ROOT, "fc01"))
sys.path.insert(0, FC03)
import pose_bl as PB
import pose_v4 as P4
import hand_deform as HD
import finger_rig5 as F5
import com_validator as CV
import equipment as EQ
import grip as GRJ
import spine as SP
import eval03 as E3
import body_material as BM

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 40
frame_variant = argv[5] if len(argv) > 5 else "03B"

BLEND = os.environ.get("FC_BLEND", os.path.join(_ROOT, "shared", "formcheck_rig.blend"))
bpy.ops.wm.open_mainfile(filepath=BLEND)

# 바디 톤 — 공용 프리셋(shared/body_material.py). rev.2 기본값 matte_gray.
BODY_TONE = os.environ.get("BODY_TONE", BM.DEFAULT)
TONE = BM.apply(preset=BODY_TONE)
# 하이브리드 리그처럼 씬에 조명이 없는 blend 를 위해 공용 대칭 스튜디오를 선택적으로 켠다.
# (기존 Grab3D 렌더는 FC_LIGHT 를 주지 않으면 종전과 완전히 같다.)
if os.environ.get("FC_LIGHT", "off") != "off":
    import lighting as LT
    print("LIGHT", LT.apply(bpy.context.scene, preset=os.environ.get("FC_LIGHT", "studio")))
print("BODY_TONE", BM.describe(TONE["cfg"]), TONE["applied"])

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}

SP_ = json.load(open(specs_path))
spec = dict(SP_[variant])


def vgroup(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices if any(g.group in want and g.weight > thr for g in v.groups)]


# ---------------------------------------------------------------- highlight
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


hl = spec.get("hl", {})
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
sk = E3.SK.load()
gr = GRJ.HandRig()


POSE_OVERRIDE = None
if os.environ.get("FC_POSE_JSON"):
    POSE_OVERRIDE = json.load(open(os.environ["FC_POSE_JSON"]))["bones"]
    # 단위 보정: Grab3D 리그는 cm(bone 100.2), 하이브리드는 m(bone 1.07) → 이동 성분만 나눈다.
    _mx = max(abs(m[0][3]) + abs(m[1][3]) + abs(m[2][3]) for m in POSE_OVERRIDE.values())
    _unit = 0.01 if _mx > 20 else 1.0
    if _unit != 1.0:
        for _b in POSE_OVERRIDE:
            for _r in (0, 1, 2):
                POSE_OVERRIDE[_b][_r][3] *= _unit
    print("POSE_OVERRIDE", os.environ["FC_POSE_JSON"], len(POSE_OVERRIDE), "bones unit", _unit)


def pose_of(sp):
    """pose_v4 + 요추 분배 + 손목 너클 정렬 → (D, pos). 순수 모델과 **같은 함수**를 쓴다.

    FC_POSE_JSON 이 있으면(Grab3D → 하이브리드 비교) 다른 리그의 본 월드 행렬을 그대로 얹는다.
    """
    rig2 = P4.make_rig(arm)
    if POSE_OVERRIDE:
        from mathutils import Matrix
        for b, m in POSE_OVERRIDE.items():
            pb = arm.pose.bones.get(b)
            if pb is not None:
                pb.matrix = Matrix(m)
        bpy.context.view_layer.update()
        rig2.pos = {k: np.array(arm.pose.bones[k].head) if k in arm.pose.bones else np.zeros(3)
                    for k in rig2.chain}
        return {k: np.array([1.0, 0.0, 0.0, 0.0]) for k in rig2.chain}, rig2
    D = P4.solve(rig2, sp)
    D = SP.apply(D, sp["torso"], profile=sp.get("profile", "neutral"))
    for side in ("Left", "Right"):
        rest = gr.rest_joints(side)
        mcp = rest["index"][0] - rest["pinky"][0]
        D, _ang = E3.IK.twist_hand(D, side, sk.head, mcp, np.array([1.0, 0.0, 0.0]),
                                   bones=F5.bone_names(side), palm_target=sp.get("palm"),
                                   palm_rest=-gr.frame(side)["N"])
    rig2.apply(D)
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


# 손가락 — 바 그립(주먹)은 rest 메시에서 말아 둔다(자세를 따라간다)
if spec.get("fingers") and os.environ.get("FC_HAND", "1") == "1":
    import hand_deform as HD
    for _s in ("Left", "Right"):
        try:
            HD.apply(mesh, _s, preset=spec["fingers"], verbose=False)
        except Exception as _e:      # noqa: BLE001
            print("HAND_DEFORM_FAIL", _s, _e)

# 기준 변형 프레임
D_ref, rig_ref = pose_of(SP_[frame_variant])

co_ref = all_co()
zmin_ref = float(co_ref[:, 2].min())
rp0 = {k: np.array(v) for k, v in rig_ref.pos.items()}
yref = 0.5 * (float(rp0["LeftFoot"][1]) + float(rp0["LeftToeBase"][1]))
co_ref = co_ref - np.array([0, yref, zmin_ref])

D, rig = pose_of(spec)
co = all_co()
zmin = float(co[:, 2].min())
rig_pos0 = {k: np.array(v) for k, v in rig.pos.items()}
ymid = 0.5 * (float(rig_pos0["LeftFoot"][1]) + float(rig_pos0["LeftToeBase"][1]))
arm.location = (0.0, -ymid, -zmin)
bpy.context.view_layer.update()
co = all_co()
POS = {k: np.array(v) + np.array([0, arm.location.y, arm.location.z]) for k, v in rig.pos.items()}
top = float(co[:, 2].max())
ymin, ymax = float(co[:, 1].min()), float(co[:, 1].max())

# ---------------------------------------------------------------- 바벨
bar = EQ.Barbell(kind=spec.get("bar_kind", "olympic"), plates=spec.get("plates_kg", [10]))


if spec.get("bar_mode", "floor") == "hold":
    # 바 축을 **손 그립 중심**에 놓는다 — 손 메시에서 손목 슬랩의 무게중심(월드)
    hid = {}
    for s in ("Left", "Right"):
        ids = vgroup([f"{s}Hand"] + F5.bone_names(s))
        hid[s] = ids
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    cen = {}
    for s in ("Left", "Right"):
        P = np.array([mw @ m2.vertices[i].co for i in hid[s]]) * 100.0
        wrist = np.asarray(POS[f"{s}Hand"], float) * 100.0
        P[:, 2] += arm.location.z * 100.0
        P[:, 1] += arm.location.y * 100.0
        near = P[np.abs(P[:, 0] - wrist[0]) < 6.0]
        cen[s] = near.mean(0) if len(near) else P.mean(0)
    ev.to_mesh_clear()
    bar_y = 0.5 * (cen["Left"][1] + cen["Right"][1]) / 100.0
    bar_z = 0.5 * (cen["Left"][2] + cen["Right"][2]) / 100.0
    # 그립 깊이 보정 — 손 메시 최소 반경거리가 샤프트 반지름이 되도록 손바닥 법선 방향으로 민다
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    r_shaft = bar.shaft_radius_m
    for _it in range(int(os.environ.get('GRIP_CAL_IT', '0'))):
        rads, dirs = [], []
        for s_ in ("Left", "Right"):
            P = np.array([mw @ m2.vertices[i].co for i in hid[s_]])
            P[:, 0] *= 100.0; P[:, 1] *= 100.0; P[:, 2] *= 100.0
            P[:, 1] += arm.location.y * 100.0
            P[:, 2] += arm.location.z * 100.0
            rel = P - np.array([P[:, 0].mean(), bar_y * 100.0, bar_z * 100.0])
            along = rel[:, 0]
            rad = np.linalg.norm(rel[:, 1:], axis=1)
            msk = np.abs(along) < 4.5
            if msk.sum() > 10:
                rads.append(float(rad[msk].min()) / 100.0)
                palm = PB.q_apply(np.asarray(D[f"{s_}Hand"], float), -gr.frame(s_)["N"])
                d2 = np.array([0.0, palm[1], palm[2]])
                n2 = np.linalg.norm(d2)
                dirs.append(d2 / n2 if n2 > 1e-6 else np.array([0.0, -1.0, 0.0]))
        if not rads:
            break
        delta = r_shaft - float(np.mean(rads))
        if abs(delta) < 0.001:
            break
        d_avg = np.mean(dirs, axis=0)
        d_avg = d_avg / (np.linalg.norm(d_avg) + 1e-12)
        bar_y += float(d_avg[1] * delta)
        bar_z += float(d_avg[2] * delta)
    ev.to_mesh_clear()
    bar.hold(axis_z_m=float(bar_z), y_m=float(bar_y))
    spec = dict(spec)
    spec["grip_points"] = {s_: [round(float(cen[s_][0]) / 100.0, 4),
                                round(float(bar_y), 4), round(float(bar_z), 4)]
                           for s_ in ("Left", "Right")}
    print("BAR_HOLD", json.dumps(dict(y=round(bar_y, 4), z=round(bar_z, 4),
                                      half_w=round(0.5 * (abs(cen["Left"][0]) + abs(cen["Right"][0])) / 100.0, 4),
                                      grip=spec["grip_points"])), flush=True)
else:
    bar.place(y_m=float(spec["bar_y_m"]))


def mat(name, rgb, metallic=0.0, rough=0.4):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


M_STEEL = mat("bar_steel", (0.62, 0.64, 0.68), 1.0, 0.22)
M_PLATE = mat("bar_plate", (0.10, 0.105, 0.12), 0.85, 0.42)
M_RUBBER = mat("bar_rubber", (0.05, 0.052, 0.058), 0.0, 0.6)

objs = []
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
    objs.append(ob)
    if pr["material"] == "plate":
        for extra, (rad, dep, matname, mm) in {
            "hub": (0.055, pr["length_m"] * 1.12, M_STEEL, M_STEEL),
            "ring": (pr["radius_m"] * 0.62, pr["length_m"] * 1.04, M_PLATE, M_PLATE),
        }.items():
            bpy.ops.mesh.primitive_cylinder_add(radius=rad, depth=dep, vertices=40, location=c)
            ex = bpy.context.object
            ex.rotation_mode = "QUATERNION"
            ex.rotation_quaternion = Vector(tuple(pr["axis"])).to_track_quat("Z", "Y")
            ex.name = pr["name"] + "_" + extra
            ex.data.materials.append(matname)
            objs.append(ex)

# 접지 그림자(플레이트가 바닥에 닿는 것을 '보이게' 한다)
bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0, 0, 0))
floor = bpy.context.object
floor.name = "shadow_catcher"
floor.is_shadow_catcher = True

# ---------------------------------------------------------------- 실측
if tag == "hand":
    ids = vgroup(["LeftHand"] + F5.bone_names("Left"))
elif tag == "lumbar":
    ids = vgroup(["Spine02", "Spine01", "Hips", "ERECTOR_SPINAE", "CORE"])
elif tag == "bar":
    ids = vgroup(["LeftFoot", "LeftToeBase", "LeftLeg", "LeftUpLeg"])
else:
    ids = list(range(len(co)))

contact = co[co[:, 2] < 0.006]
left = contact[contact[:, 0] > 0.0]
right = contact[contact[:, 0] <= 0.0]
GROUPS = {"left_foot": left, "right_foot": right}
hands, feet = {}, {}
for s in ("Left", "Right"):
    hid = vgroup([f"{s}Hand"] + F5.bone_names(s))
    if hid:
        hands[s] = co[hid].mean(0)
    fid = vgroup([f"{s}Foot", f"{s}ToeBase"])
    if fid:
        feet[s] = co[fid].mean(0)
top_pt = co[co[:, 2] > co[:, 2].max() - 0.015].mean(0)
COM = CV.evaluate(POS, GROUPS, mode="dual_foot", hands=hands, feet=feet, head_top=top_pt,
                  reference="_NONE_", ap_tolerance_mm=999.0, min_margin_mm=0.0,
                  load=bar.load_at(), body_mass_kg=float(spec.get("body_mass_kg", 75.0)))
meas = P4.measure(rig, D, spec)
spm = SP.measure(POS, spec["torso"])
align = CV.bar_alignment(POS, np.array(COM["com_mm"]) / 1000.0, bar)

# 그립 접촉 — **메시**로 (본 모델이 아니라 실제 손 표면)
grip_m = {}
for s in ("Left", "Right"):
    wrist = np.asarray(POS[f"{s}Hand"], float)
    hand_D = np.asarray(D[f"{s}Hand"], float)
    j = GRJ.finger_joints(gr, s, wrist, hand_D, preset=spec.get("fingers", "bar_grip"),
                          scale=GRJ.scale_for(bar.shaft_radius_m * 2000.0))
    g = GRJ.metrics(gr, s, j, np.asarray(spec["grip_points"][s], float), np.array([1.0, 0.0, 0.0]),
                    bar.shaft_radius_m, palm_point=GRJ.palm_point_world(gr, s, wrist, hand_D))
    # 메시 기반: 바 축에서 손 메시 표면까지 최소 반경거리
    hid = vgroup([f"{s}Hand"] + F5.bone_names(s))
    P = co[hid] if hid else np.zeros((0, 3))
    if len(P):
        rel = P - np.array(spec["grip_points"][s], float)
        along = rel @ np.array([1.0, 0.0, 0.0])
        rad = np.linalg.norm(rel - np.outer(along, [1.0, 0.0, 0.0]), axis=1)
        m = np.abs(along) < 0.045
        g["mesh_min_radial_mm"] = round(float(rad[m].min()) * 1000.0, 2)
        g["mesh_contact_v"] = int((rad[m] < bar.shaft_radius_m + 0.002).sum())
        g["mesh_penetration_mm"] = round((bar.shaft_radius_m - float(rad[m].min())) * 1000.0, 2)
    grip_m[s] = g
# 정강이–바: 메시 앞면
shin_ids = vgroup(["LeftLeg", "LeftFoot"])
if shin_ids:
    P = co[shin_ids]
    zb = bar.axis()["point"][2]
    band = P[(P[:, 2] > zb - 0.02) & (P[:, 2] < zb + 0.05) & (P[:, 1] < float(POS["LeftLeg"][1]) + 0.10)]
    shin_front_y = float(band[:, 1].min()) if len(band) else float("nan")
    shin_mesh_gap = (bar.axis()["point"][1] - shin_front_y) * -1000.0
else:
    shin_mesh_gap = float("nan")
# ---- 05: 갈비(흉곽 하단) ↔ 골반(전상장골극) 거리 — '갈비 들림'의 메시 증거
def _mesh_pts(names, mask_fn=None):
    ids = vgroup(names)
    if not ids:
        return np.zeros((0, 3))
    P = co[ids].copy() * 100.0          # cm
    return P[mask_fn(P)] if mask_fn is not None else P


_rib = _mesh_pts(["CHEST", "CORE"], lambda P: P[:, 1] < float(POS["Spine"][1]) * 100.0 + 4.0)
_pel = _mesh_pts(["Hips"], lambda P: (P[:, 1] < 2.0) & (np.abs(P[:, 0]) > 6.0) & (np.abs(P[:, 0]) < 16.0))
if len(_rib) and len(_pel):
    rib_low = _rib[np.argmin(_rib[:, 2])]
    pel_top = _pel[np.argmax(_pel[:, 2])]
    RIB_PELVIS = dict(rib_low=[round(float(v), 1) for v in rib_low],
                      pelvis_top=[round(float(v), 1) for v in pel_top],
                      gap_mm=round(float(np.linalg.norm(rib_low - pel_top)) * 10.0, 1),
                      dy_mm=round(float(rib_low[1] - pel_top[1]) * 10.0, 1),
                      dz_mm=round(float(rib_low[2] - pel_top[2]) * 10.0, 1))
else:
    RIB_PELVIS = dict(error="no verts")

_plates = [o for o in objs if o.name.startswith("plate_") and not o.name.endswith("_rim")]
plate_gap = min(float(o.matrix_world.translation.z) - max(o.dimensions) / 2 for o in _plates) * 1000.0

# ---------------------------------------------------------------- 카메라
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
    fwd = Vector((-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)))
    right = Vector((math.sin(a), math.cos(a), 0.0))
    up = right.cross(fwd).normalized()
    return fwd, right, up


def camera(ortho, tgt, yaw, pitch=7.0, dist=8.0):
    CAM.update(ortho=float(ortho), yaw=yaw, pitch=pitch, target=[float(x) for x in tgt])
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"; cam_d.ortho_scale = float(ortho)
    cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cob = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cob)
    t = Vector(tuple(tgt))
    a, p = math.radians(yaw), math.radians(pitch)
    to_cam = Vector((math.cos(a) * math.cos(p), -math.sin(a) * math.cos(p), math.sin(p)))
    cob.location = t + to_cam * dist
    cob.rotation_euler = (t - cob.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cob
    return cob


def fit_camera(pts, yaw, pitch, W, H, margin=0.10, dist=8.0, cam_dir=None, center_pts=None):
    P = np.array([[p[0], p[1], p[2]] for p in pts], float)
    if cam_dir is None:
        fwd, right, up = _basis(yaw, pitch)
    else:
        fwd = (-Vector(tuple(cam_dir))).normalized()
        right = fwd.cross(Vector((0, 0, 1)))
        if right.length < 1e-6:
            right = Vector((1, 0, 0))
        right.normalize()
        up = right.cross(fwd).normalized()
    r = np.array(right); u = np.array(up)
    x = P @ r; y = P @ u
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    bw, bh = float(x.max() - x.min()), float(y.max() - y.min())
    m = max(0.02, margin)
    ortho = max(bw * max(W, H) / W, bh * max(W, H) / H) / (1.0 - 2 * m)
    C = np.array(center_pts, float) if center_pts is not None else P
    c = C.mean(0)
    if center_pts is None:
        c = c + r * (cx - float(c @ r)) + u * (cy - float(c @ u))
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"
    cam_d.ortho_scale = float(ortho); cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(c)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=yaw, pitch=pitch, target=[float(v) for v in c],
               bbox=[round(bw, 3), round(bh, 3)], margin=m)
    return cam


RES = {"side": (900, 1150), "three": (880, 1080), "front": (760, 1080),
       "lumbar": (1000, 760), "hand": (820, 820), "bar": (940, 720)}

if tag == "side":
    W, H = RES[tag]
    fit_camera(co_ref[::37], float(os.environ.get("SIDE_YAW", 25.0)), 5.0, W, H, margin=0.05)
elif tag == "three":
    W, H = RES[tag]
    fit_camera(co_ref[::37], 52.0, 8.0, W, H, margin=0.06)
elif tag == "front":
    W, H = RES[tag]
    _bz = float(bar.axis()["point"][2]) if "bar" in dir() else 1.5
    _bpts = [(-0.68, float(bar.axis()["point"][1]), _bz), (0.68, float(bar.axis()["point"][1]), _bz)]
    fit_camera(list(co_ref[::37]) + _bpts, 90.0, 3.0, W, H, margin=0.04)
elif tag == "lumbar":
    W, H = RES[tag]
    ctr = 0.5 * (np.asarray(POS["Hips"], float) + np.asarray(POS["neck"], float))
    ctr = ctr + np.array([0.0, 0.0, -0.02])
    camera(float(os.environ.get("LUMBAR_ORTHO", "1.22")), ctr, float(os.environ.get("SIDE_YAW", 25.0)), pitch=4.0)
elif tag == "hand":
    W, H = RES[tag]
    hid = vgroup(["LeftHand"] + F5.bone_names("Left"))
    P = co[hid]
    wrist = np.asarray(POS["LeftHand"], float)
    hand_D = np.asarray(D["LeftHand"], float)
    palm = PB.q_apply(hand_D, -gr.frame("Left")["N"])
    fing = PB.q_apply(hand_D, gr.frame("Left")["F"])
    knuck = PB.q_apply(hand_D, gr.rest_joints("Left")["index"][0] - gr.rest_joints("Left")["pinky"][0])
    knuck = knuck / (np.linalg.norm(knuck) + 1e-12)
    d = np.array(knuck) * 0.40 + np.array(palm) * 0.55 + np.array([0.30, 0.0, 0.30])
    d = d / np.linalg.norm(d)
    fit_camera(P[::2], 0.0, 0.0, W, H, margin=0.12, dist=2.0, cam_dir=d)
elif tag == "bar":
    W, H = RES[tag]
    zb = bar.axis()["point"][2]
    pts = [p for p in co_ref[::7] if p[2] < 0.42]
    pts = pts + [(-0.30, bar.axis()["point"][1], 0.0), (0.30, bar.axis()["point"][1], 0.0)]
    fit_camera(pts, float(os.environ.get("BAR_YAW", 20.0)), 4.0, W, H, margin=0.05)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
bpy.ops.render.render(write_still=True)

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM, meas=meas, spine=spm,
           body_tone={"preset": TONE["preset"], "base": list(TONE["cfg"]["base"]),
                      "roughness": TONE["cfg"]["roughness"], "specular": TONE["cfg"]["specular"]},
           com=COM, align=align, grip=grip_m, rib_pelvis=RIB_PELVIS,
           shin_mesh_gap_mm=round(shin_mesh_gap, 1),
           plate_gap_mm=round(plate_gap, 2), bar=dict(axis=[round(x, 4) for x in bar.axis()["point"]],
                                                      r_mm=round(bar.shaft_radius_m * 1000, 1),
                                                      mass=bar.total_mass_kg,
                                                      y_m=round(float(bar.axis()["point"][1]), 4)),
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items() if k in (
               "Hips", "Spine02", "Spine01", "Spine", "neck", "Head", "LeftUpLeg", "LeftLeg",
               "LeftFoot", "LeftToeBase", "LeftArm", "LeftForeArm", "LeftHand",
               "RightArm", "RightForeArm", "RightHand")},
           angles={k: round(float(v), 2) for k, v in spec.items() if isinstance(v, (int, float))})
with open(os.environ.get("FC_MANIFEST", f"{HERE}/_manifest_{variant}.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps({k: rec[k] for k in ("variant", "tag", "shin_mesh_gap_mm", "plate_gap_mm")},
                        ensure_ascii=False))
