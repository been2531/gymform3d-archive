"""render04 — 04번 bench_press 컷 렌더 (공용 벤치·5점 접지·그립 모듈 적용).

    blender -b --factory-startup -noaudio -P render04.py -- <variant> <tag> <out.png> [samples]

variant: 04A | 04B      tag: side | three | glute | feet | hand | top | bar
포즈는 `eval04`(순수 numpy) 가 푼 스펙을 그대로 Blender 리그에 적용한다 — 화면과 수치가 같은 몸이다.
"""
import sys, json, math, os
import numpy as np
import bpy
from mathutils import Vector

HERE = "/workspace/work/avsb/fc04"
for p in (HERE, "/workspace/work/avsb/shared", "/workspace/work/avsb/fc01"):
    if p not in sys.path:
        sys.path.insert(0, p)
import pose_bl as PB
import pose_v4 as P4
import spine as SP
import skeleton as SK
import equipment as EQ
import com_validator as CV
import body_material as BM
import finger_rig5 as F5
import lighting as LT
import eval04 as E

argv = sys.argv[sys.argv.index("--") + 1:]
variant, tag, out = argv[0], argv[1], argv[2]
samples = int(argv[3]) if len(argv) > 3 else 40
BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)

BODY_TONE = os.environ.get("BODY_TONE", BM.DEFAULT)
TONE = BM.apply(preset=BODY_TONE)
print("BODY_TONE", BM.describe(TONE["cfg"]))

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}


def vgroup(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices if any(g.group in want and g.weight > thr for g in v.groups)]


# ---------------------------------------------------------------- 강조(발광)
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


# A: 엉덩이 들림 = 요추 신전(빨강) / B: 5점 접지에서 실제로 일하는 가슴·전면 삼각·삼두(초록).
# 2026-12-03 전용 마스크로 교체 — 예전 B 는 벤치와 무관한 GLUTES 를 칠하고 있었다.
HL = {"04A": {"red": ["ERECTOR_SPINAE"], "green": []},
      "04B": {"red": [], "green": ["PECS_STERNAL", "DELT_ANT", "TRICEPS"]}}
hl = HL[variant]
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
sk = E.station()
station = E.station()
geo = E.geometry()
spec = E.build(SK.load(), variant, station, geo)

rig = P4.make_rig(arm)
D = P4.solve(rig, spec)
D = SP.apply(D, spec["torso"], profile=spec["profile"])
D, twist = E.apply_twist(D, spec, rig.head)
D = P4.apply_root(D, float(spec["root_pitch"]))
shift = np.asarray(spec.get("_shift", [0, 0, 0]), float)
rig.apply(D, root_shift=shift)
bpy.context.view_layer.update()
POS = {k: np.asarray(v, float) for k, v in rig.pos.items()}

# ---------------------------------------------------------------- 연부 접촉(패드 압축)
# 둔근이 패드에 닿는 면은 **살이 눌려 평평해진다**(shared/pad_contact.py).
# 조형·포즈는 그대로 두고 접촉면만 만든다 — 04A(들린 엉덩이)는 band 밖이라 0.0 mm.
PAD = {}
if os.environ.get("FC_PAD_CONTACT", "1") == "1":
    import pad_contact as PC
    PAD = PC.apply(mesh, ["GLUTES"], station.pad_z_m,
                   band_mm=float(os.environ.get("FC_PAD_BAND", "47")),
                   patch_mm=float(os.environ.get("FC_PAD_PATCH", "22")),
                   settle_mm=float(os.environ.get("FC_PAD_SETTLE", "1.0")),
                   spread=float(os.environ.get("FC_PAD_SPREAD", "0.35")))

# ---------------------------------------------------------------- 기구(벤치·랙·바)
def mat(name, rgb, metallic=0.0, rough=0.4):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


M_STEEL = mat("bar_steel", (0.32, 0.335, 0.36), 1.0, 0.30)
M_PLATE = mat("bar_plate", LT.STUDIO.get("plate_rgb", (0.135, 0.138, 0.145)), 0.0, 0.58)
M_PAD = mat("bench_pad", (0.055, 0.058, 0.065), 0.0, 0.55)


def add_prim(pr, material=None):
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
    ob.data.materials.append(material or M_STEEL)
    return ob


objs = []
WITH_RACK = os.environ.get("RACK", "1") == "1"
for pr in station.bench.mesh_primitives():
    objs.append(add_prim(pr, M_PAD if pr.get("material") == "pad" else M_STEEL))
if WITH_RACK:
    for pr in station.rack.mesh_primitives():
        objs.append(add_prim(pr, M_STEEL))

bar = station.bar
PLATE_OBJS = []
for pr in bar.mesh_primitives():
    ob = add_prim(pr, M_PLATE if pr["material"] == "plate" else M_STEEL)
    objs.append(ob)
    if pr["material"] == "plate":
        PLATE_OBJS.append(ob)
        for extra, (rad, dep, mmat) in {
            "hub": (0.055, pr["length_m"] * 1.12, M_STEEL),
            "ring": (pr["radius_m"] * 0.62, pr["length_m"] * 1.04, M_PLATE),
        }.items():
            bpy.ops.mesh.primitive_cylinder_add(radius=rad, depth=dep, vertices=40,
                                                location=pr["center"])
            ex = bpy.context.object
            ex.rotation_mode = "QUATERNION"
            ex.rotation_quaternion = Vector(tuple(pr["axis"])).to_track_quat("Z", "Y")
            ex.name = pr["name"] + "_" + extra
            ex.data.materials.append(mmat)
            objs.append(ex)
            PLATE_OBJS.append(ex)

# 조명 — 공용 대칭 스튜디오(좌우 원판이 같은 복사량을 받는다). 비대칭 키 + 앰비언트 0 이 v1 결함의 원인이었다.
if os.environ.get("FC_LIGHT", "studio") != "off":
    LIGHT = LT.apply(bpy.context.scene, preset=os.environ.get("FC_LIGHT", "studio"))
else:
    LIGHT = dict(preset="off", ambient=None, lights=[])

bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
floor = bpy.context.object
floor.name = "shadow_catcher"
floor.is_shadow_catcher = True

# ---------------------------------------------------------------- 메시 실측
dg = bpy.context.evaluated_depsgraph_get()
ev = mesh.evaluated_get(dg)
m2 = ev.to_mesh()
mw = mesh.matrix_world
co = np.array([mw @ v.co for v in m2.vertices])
ev.to_mesh_clear()
print("MESH bbox", np.round(co.min(0), 4), np.round(co.max(0), 4))


def region_z(names):
    ids = vgroup(names)
    if not ids:
        return dict(n=0, zmin=None, c=[0, 0, 0])
    P = co[ids]
    z = P[:, 2]
    lo = P[z <= np.percentile(z, 2)]
    return dict(n=len(ids), zmin=round(float(z.min()), 4), z2=round(float(np.percentile(z, 2)), 4),
                c=[round(float(x), 4) for x in lo.mean(0)],
                y=[round(float(P[:, 1].min()), 3), round(float(P[:, 1].max()), 3)])


pad_top = station.pad_z_m
MESH = dict(
    head=region_z(["Head", "head_end", "headfront"]),
    upper_back=region_z(["Spine01", "Spine"]),
    glute=region_z(["GLUTES"]),
    pelvis=region_z(["Hips"]),
    left_foot=region_z(["LeftFoot", "LeftToeBase"]),
    right_foot=region_z(["RightFoot", "RightToeBase"]),
    chest=region_z(["Spine", "Spine01", "CORE"]),
)
MESH["pad_contact"] = PAD
MESH["bench_contact_mm"] = dict(
    head=round((MESH["head"]["zmin"] - pad_top) * 1000, 1),
    upper_back=round((MESH["upper_back"]["zmin"] - pad_top) * 1000, 1),
    glute=round((MESH["glute"]["zmin"] - pad_top) * 1000, 1))
MESH["foot_contact_mm"] = dict(left=round(MESH["left_foot"]["zmin"] * 1000, 1),
                               right=round(MESH["right_foot"]["zmin"] * 1000, 1))
MESH["chest_top_z_mm"] = round(float(co[vgroup(["Spine", "Spine01", "CORE"])][:, 2].max()) * 1000, 1)

# 그립 — 손 메시 표면과 바 축의 반경거리
r_bar = bar.shaft_radius_m
ax = bar.axis()
bar_pt = np.array(ax["point"], float)
GM = {}
for s in ("Left", "Right"):
    ids = vgroup([f"{s}Hand"] + F5.bone_names(s))
    if not ids:
        continue
    P = co[ids]
    gp = np.array(station.grips(E.GRIP_WIDTH_MM)[s], float)   # 이 손의 바 그립점
    rel = P - gp
    along = rel @ np.array([1.0, 0.0, 0.0])
    rad = np.linalg.norm(rel - np.outer(along, [1.0, 0.0, 0.0]), axis=1)
    m = np.abs(along) < 0.05
    GM[s] = dict(min_radial_mm=round(float(rad[m].min()) * 1000, 2),
                 contact_v=int((rad[m] < r_bar + 0.002).sum()),
                 penetration_mm=round((r_bar - float(rad[m].min())) * 1000, 2),
                 wrist=[round(float(x), 4) for x in POS[f"{s}Hand"]])
MESH["grip_mesh"] = GM
# 팔꿈치·손목 높이(패드 위)
MESH["elbow_z_mm"] = round(float(POS["LeftForeArm"][2]) * 1000, 1)
MESH["pad_top_mm"] = round(pad_top * 1000, 1)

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


def camera(ortho, tgt, yaw, pitch=7.0, dist=8.0):
    CAM.update(ortho=float(ortho), yaw=float(yaw), pitch=float(pitch),
               target=[float(x) for x in tgt])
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


def _basis(yaw, pitch):
    a, p = math.radians(yaw), math.radians(pitch)
    fwd = Vector((-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)))
    right = Vector((math.sin(a), math.cos(a), 0.0))
    up = right.cross(fwd).normalized()
    return fwd, right, up


def fit_camera(pts, yaw, pitch, W, H, margin=0.08, dist=8.0):
    P = np.array([[p[0], p[1], p[2]] for p in pts], float)
    fwd, right, up = _basis(yaw, pitch)
    r = np.array(right); u = np.array(up)
    x = P @ r; y = P @ u
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    bw, bh = float(x.max() - x.min()), float(y.max() - y.min())
    m = max(0.02, margin)
    ortho = max(bw * max(W, H) / W, bh * max(W, H) / H) / (1.0 - 2 * m)
    c = P.mean(0)
    c = c + r * (cx - float(c @ r)) + u * (cy - float(c @ u))
    # ★ 구도 게이트 — 위 식은 "월드 bbox"로만 맞추므로, 카메라 축 사영에서 원판 테두리가
    #   프레임을 넘는 경우가 생긴다(v1: 바깥 원판이 잘려 '잘린 판'처럼 보였다). 실제 사영으로 확인해 넓힌다.
    for _ in range(4):
        _ppu = max(W, H) / ortho
        _x = P @ r - float(c @ r)
        _y = P @ u - float(c @ u)
        _need = max((_x.max() - _x.min()) * _ppu / (W * (1.0 - 2 * m)),
                    (_y.max() - _y.min()) * _ppu / (H * (1.0 - 2 * m)))
        if _need <= 1.0:
            break
        ortho *= _need * 1.01
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"
    cam_d.ortho_scale = float(ortho); cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
    cam.location = Vector(tuple(c)) + Vector(fwd) * (-dist)
    cam.rotation_euler = Vector(fwd).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    CAM.update(ortho=float(ortho), yaw=float(yaw), pitch=float(pitch),
               target=[float(v) for v in c], bbox=[round(bw, 3), round(bh, 3)], margin=m)
    return cam


if tag == "probe":
    with open(f"{HERE}/_manifest_{variant}.jsonl", "a") as fh:
        fh.write(json.dumps(dict(variant=variant, tag="probe", mesh=MESH), ensure_ascii=False) + "\n")
    print("PROBE", json.dumps(dict(bench=MESH["bench_contact_mm"], feet=MESH["foot_contact_mm"],
                                   chest=MESH["chest_top_z_mm"], grip=GM), ensure_ascii=False))
    raise SystemExit(0)

RES = {"side": (960, 1150), "three": (860, 1020), "glute": (940, 720),
       "feet": (840, 700), "hand": (780, 780), "top": (940, 860), "bar": (900, 700),
       "plates": (1300, 700)}
SIDE_YAW = float(os.environ.get("SIDE_YAW", "38.0"))
SIDE_PITCH = float(os.environ.get("SIDE_PITCH", "22.0"))
# 프레임 = 몸 + 패드 모서리 + 바닥(랙·기둥은 구도 밖으로) — A/B 가 **같은 카메라**를 쓴다
pad_y = station.pad_span_y
GEAR = [p for p in co[::7]] + [[x, y, 0.0] for x in (-0.30, 0.30) for y in (pad_y[0], pad_y[1])] \
    + [[x, y, 0.0] for x in (-0.26, 0.26) for y in (-0.58, 0.20)]
# 원판 테두리도 구도에 넣는다 — 바깥 원판이 프레임에 잘리면 "잘린 판"처럼 보인다(v1 결함)
for _d in LT.discs_from_bar(bar):
    _xc, _yc, _zc = _d["center"]
    _r = _d["r_m"]
    GEAR += [[_xc, _yc + _r * np.cos(t), _zc + _r * np.sin(t)]
             for t in np.linspace(0.0, 2.0 * np.pi, 9)[:-1]]

CAMS = f"{HERE}/_cams.json"
_saved = {}
if os.path.exists(CAMS):
    _saved = json.load(open(CAMS))
_reuse = os.environ.get("FC_CAM_REUSE", "0") == "1" and tag in _saved

if tag == "side":
    W, H = RES[tag]
    if _reuse:
        c = _saved[tag]; camera(c["ortho"], c["target"], c["yaw"], c["pitch"])
    else:
        fit_camera(GEAR, SIDE_YAW, SIDE_PITCH, W, H, margin=0.03)
        json.dump(dict(_saved, side=CAM), open(CAMS, "w"))
elif tag == "three":
    W, H = RES[tag]
    if _reuse:
        c = _saved[tag]; camera(c["ortho"], c["target"], c["yaw"], c["pitch"])
    else:
        fit_camera(GEAR, 62.0, 16.0, W, H, margin=0.05)
        json.dump(dict(_saved, three=CAM), open(CAMS, "w"))
elif tag == "glute":
    W, H = RES[tag]
    ctr = np.asarray(POS["Hips"], float) + np.array([0.0, -0.10, -0.03])
    if _reuse:
        c = _saved[tag]; camera(c["ortho"], c["target"], c["yaw"], c["pitch"])
    else:
        camera(float(os.environ.get("GLUTE_ORTHO", "0.66")), ctr, 22.0, pitch=6.0)
        json.dump(dict(_saved, glute=CAM), open(CAMS, "w"))
elif tag == "feet":
    W, H = RES[tag]
    ctr = np.asarray(POS["LeftFoot"], float) + np.array([0.0, -0.04, -0.04])
    if _reuse:
        c = _saved[tag]; camera(c["ortho"], c["target"], c["yaw"], c["pitch"])
    else:
        camera(float(os.environ.get("FEET_ORTHO", "0.62")), ctr, 26.0, pitch=8.0)
        json.dump(dict(_saved, feet=CAM), open(CAMS, "w"))
elif tag == "hand":
    W, H = RES[tag]
    ids = vgroup(["LeftHand"] + F5.bone_names("Left"))
    P = co[ids]
    # 1:1 증거는 **손과 바만** 남긴다 — 원판이 바 축 바로 옆에 있어 시선을 다 가린다
    if os.environ.get("HIDE_PLATES", "1") == "1":
        for o in PLATE_OBJS:
            o.hide_render = True
    # 손이 바를 **어떻게 쥐었는가**는 바 축 방향에서 봐야 보인다 — 손바닥 아래·손가락 위·엄지 옆.
    # (v1 은 손바닥 법선과 손끝의 중간에서 찍어 "손등 위에서 내려다보는" 구도가 됐다)
    view = os.environ.get("HAND_VIEW", "axis")
    if view == "axis":
        d = np.array([0.93, 0.26, 0.26])
    elif view == "top":
        d = np.array([0.35, 0.25, 0.90])
    elif view == "front":
        d = np.array([0.25, 0.92, 0.30])
    elif view == "low":
        d = np.array([0.90, 0.20, -0.38])
    else:
        hand_D = np.asarray(D["LeftHand"], float)
        palm = PB.q_apply(hand_D, -E._hand_rig().frame("Left")["N"])
        fing = PB.q_apply(hand_D, E._hand_rig().frame("Left")["F"])
        d = np.array(fing) * 0.5 + np.array(palm) * 0.5 + np.array([0.35, 0.0, -0.35])
    d = d / np.linalg.norm(d)
    cam_d = bpy.data.cameras.new("cam"); cam_d.type = "ORTHO"
    cam_d.ortho_scale = float(os.environ.get("HAND_ORTHO", "0.26"))
    cam_d.clip_start = 0.01; cam_d.clip_end = 100
    cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam)
    gp = np.array(station.grips(E.GRIP_WIDTH_MM)["Left"], float)
    ctr = np.array(POS["LeftHand"], float) * 0.45 + gp * 0.55
    cam.location = Vector(tuple(ctr + d * 1.2))
    cam.rotation_euler = Vector(-d).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    # 사영 QC(원판 휘도)가 이 샷에서도 돌도록 카메라 규약을 기록한다
    CAM.update(ortho=float(cam_d.ortho_scale), yaw=0.0, pitch=0.0,
               target=[float(v) for v in ctr], view=[float(v) for v in d], ortho_view=True)
elif tag == "plates":
    # 좌우 원판 **균일 조명 QC 전용** — 본체(side)와 **같은 카메라**에서 몸만 가린다.
    #   · 두 원판이 보는 쪽 면이 같아야 비교가 성립한다(가까운 원판=바깥 면, 먼 원판=안쪽 면, 둘 다 +x 법선).
    #   · 몸이 먼 원판을 반쯤 가리므로 몸을 끄고 **조명만의 좌우 균일성**을 잰다.
    #   · 하이라이트·림이 좌우 어긋나면 여기서 Δ가 커진다.
    W, H = RES["side"]
    mesh.hide_render = True
    if _saved.get("side"):
        c = _saved["side"]
        cam = camera(c["ortho"], c["target"], c["yaw"], c["pitch"])
    else:
        fit_camera(GEAR, SIDE_YAW, SIDE_PITCH, W, H, margin=0.03)
elif tag == "top":
    W, H = RES[tag]
    ctr = np.array([0.0, 0.15, 0.45])
    camera(float(os.environ.get("TOP_ORTHO", "1.45")), ctr, 0.0, pitch=84.0)
elif tag == "bar":
    W, H = RES[tag]
    ctr = bar_pt + np.array([0.0, 0.0, 0.0])
    camera(float(os.environ.get("BAR_ORTHO", "0.55")), bar_pt, 90.0, pitch=4.0)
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

# 좌우 원판 휘도 QC — 렌더 픽셀에서 직접 잰다(카메라 사영 → 원판 원판 안 평균)
try:
    # Blender 내장 파이썬에는 PIL 이 없다 → 여기서는 **사영 좌표만** 남기고,
    # 휘도 측정은 compose04(시스템 파이썬)가 같은 기록으로 한다.
    DISCS = LT.discs_from_bar(bar)
    PT = dict(discs=LT.project_discs(CAM, (W, H), DISCS))
except Exception as _e:                      # noqa: BLE001 — QC 실패가 렌더를 막지는 않는다
    PT = dict(error=str(_e))
print("PLATE_DISCS", json.dumps(PT, ensure_ascii=False)[:400])

rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM,
           body_tone={"preset": TONE["preset"]}, mesh=MESH, lighting=LIGHT, plate_tone=PT,
           spec={k: v for k, v in spec.items() if isinstance(v, (int, float, str))},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine02", "Spine01", "Spine", "neck", "Head", "LeftUpLeg",
                            "LeftLeg", "LeftFoot", "LeftToeBase", "LeftArm", "LeftForeArm",
                            "LeftHand", "RightArm", "RightForeArm", "RightHand")},
           bar=dict(axis=[round(float(x), 4) for x in ax["point"]], r_mm=round(r_bar * 1000, 1),
                    mass=bar.total_mass_kg),
           station=dict(pad_top_mm=round(pad_top * 1000, 1),
                        pad_y=[round(float(x) * 1000, 1) for x in station.pad_span_y],
                        rack_hook_mm=station.rack.p["hook_z_mm"]))
with open(f"{HERE}/_manifest_{variant}.jsonl", "a") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps({k: rec[k] for k in ("variant", "tag")}, ensure_ascii=False),
      "bench", MESH["bench_contact_mm"], "feet", MESH["foot_contact_mm"], "grip", GM)
