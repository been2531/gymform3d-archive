"""render07 — 07번 bent_over_row 컷 렌더 (공용 기구·그립·척추·매트 톤).

    blender -b --factory-startup -noaudio -P render07.py -- <specs.json> <variant> <tag> <out.png> [samples] [frame_variant]

tag: side | three | front | hand | bar | spine
바는 **손에 들려** 있다(spec 의 bar_y_m · bar_z_m — solve07 이 손 앵커에서 낸 값).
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
import lighting as LT
import balance as BAL

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant, tag, out = argv[0], argv[1], argv[2], argv[3]
samples = int(argv[4]) if len(argv) > 4 else 40
frame_variant = argv[5] if len(argv) > 5 else variant

BLEND = os.environ.get("FC_BLEND", os.path.join(_ROOT, "shared", "formcheck_rig.blend"))
bpy.ops.wm.open_mainfile(filepath=BLEND)

BODY_TONE = os.environ.get("BODY_TONE", BM.DEFAULT)
TONE = BM.apply(preset=BODY_TONE)
if os.environ.get("FC_LIGHT", "studio") != "off":
    print("LIGHT", LT.apply(bpy.context.scene, preset=os.environ.get("FC_LIGHT", "studio")))
_w = bpy.context.scene.world
if _w is not None:
    _w.use_nodes = True
    for _n in _w.node_tree.nodes:
        if _n.type == "BACKGROUND":
            _n.inputs[0].default_value = (0.018, 0.019, 0.023, 1.0)

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
SP_ = json.load(open(specs_path))
spec = dict(SP_[variant])


def vgroup(names, thr=0.35):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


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

sk = E3.SK.load()
gr = GRJ.HandRig()


def pose_of(sp):
    rig2 = P4.make_rig(arm)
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


if spec.get("fingers") and os.environ.get("FC_HAND_DEFORM", "0") == "1":
    for _s in ("Left", "Right"):
        HD.apply(mesh, _s, preset=spec["fingers"], verbose=False)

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

# ---------------------------------------------------------------- 바(손에 들림)
bar = EQ.Barbell(kind=spec.get("bar_kind", "olympic"), plates=spec.get("plates_kg", [10]))
bar_z, bar_y = float(spec["bar_z_m"]), float(spec["bar_y_m"])
# 손 메시 실측 보정 — 모델 앵커는 손바닥을 평면으로 보므로 메시 손바닥 살이 바를 10 mm 파고든다.
# 손-바 최소 반경이 샤프트 반지름이 되도록 **손바닥 법선 방향**으로 바를 민다(04·05 와 같은 규칙).
for _it in range(int(os.environ.get("GRIP_CAL_IT", "5"))):
    rads, dirs = [], []
    for s_ in ("Left", "Right"):
        hid = vgroup([f"{s_}Hand"] + F5.bone_names(s_))
        P = co[hid]
        gx = float(spec["grip_points"][s_][0])
        rel = P - np.array([gx, bar_y, bar_z])
        along = rel @ np.array([1.0, 0.0, 0.0])
        rad = np.linalg.norm(rel - np.outer(along, [1.0, 0.0, 0.0]), axis=1)
        m = np.abs(along) < 0.045
        if m.sum() > 10:
            rads.append(float(rad[m].min()))
            palm = PB.q_apply(np.asarray(D[f"{s_}Hand"], float), -gr.frame(s_)["N"])
            d2 = np.array([0.0, palm[1], palm[2]])
            n2 = np.linalg.norm(d2)
            dirs.append(d2 / n2 if n2 > 1e-6 else np.array([0.0, -1.0, 0.0]))
    if not rads:
        break
    delta = bar.shaft_radius_m - float(np.mean(rads))
    if abs(delta) < 0.0005:
        break
    d_avg = np.mean(dirs, axis=0)
    d_avg = d_avg / (np.linalg.norm(d_avg) + 1e-12)
    bar_y += float(d_avg[1] * delta)
    bar_z += float(d_avg[2] * delta)
    print("GRIP_CAL", _it, round(float(np.mean(rads)) * 1000, 2), "-> shift", round(delta * 1000, 2))
bar.hold(axis_z_m=float(bar_z), y_m=float(bar_y))
spec = dict(spec)
spec["bar_y_m"], spec["bar_z_m"] = round(float(bar_y), 5), round(float(bar_z), 5)
spec["grip_points"] = {s_: [round(float(spec["grip_points"][s_][0]), 5), round(float(bar_y), 5),
                            round(float(bar_z), 5)] for s_ in ("Left", "Right")}
print("BAR", json.dumps(dict(y=round(bar_y, 4), z=round(bar_z, 4))))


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
        for extra, (rad, dep, mn) in {"hub": (0.055, pr["length_m"] * 1.12, M_STEEL),
                                      "ring": (pr["radius_m"] * 0.62, pr["length_m"] * 1.04, M_PLATE)}.items():
            bpy.ops.mesh.primitive_cylinder_add(radius=rad, depth=dep, vertices=40, location=c)
            ex = bpy.context.object
            ex.rotation_mode = "QUATERNION"
            ex.rotation_quaternion = Vector(tuple(pr["axis"])).to_track_quat("Z", "Y")
            ex.name = pr["name"] + "_" + extra
            ex.data.materials.append(mn)
            objs.append(ex)

# 매트(그레이)
mt = bpy.data.materials.new("mat_floor")
mt.use_nodes = True
mb = mt.node_tree.nodes["Principled BSDF"]
mb.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1)
mb.inputs["Roughness"].default_value = 0.72
bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0, 0, 0))
bpy.context.object.name = "mat_floor"
bpy.context.object.data.materials.append(mt)

# ---------------------------------------------------------------- 실측
contact = co[co[:, 2] < 0.008]
left = contact[contact[:, 0] > 0.0]
right = contact[contact[:, 0] <= 0.0]
GROUPS = {"left_foot": left, "right_foot": right}


def vmin(names, thr=0.5):
    ids = vgroup(names, thr)
    return (co[ids][:, 2].min() * 1000.0) if ids else float("nan")


FEET = {s: dict(sole_mm=round(float(vmin([f"{s}Foot", f"{s}ToeBase"])), 1),
                n=int((co[vgroup([f"{s}Foot", f"{s}ToeBase"])][:, 2] < 0.004).sum())) for s in ("Left", "Right")}
GRIPM = {}
for s in ("Left", "Right"):
    wrist = np.asarray(POS[f"{s}Hand"], float)
    hand_D = np.asarray(D[f"{s}Hand"], float)
    gp = np.asarray(spec["grip_points"][s], float)
    hid = vgroup([f"{s}Hand"] + F5.bone_names(s))
    P = co[hid]
    rel = P - gp
    along = rel @ np.array([1.0, 0.0, 0.0])
    rad = np.linalg.norm(rel - np.outer(along, [1.0, 0.0, 0.0]), axis=1)
    m = np.abs(along) < 0.045
    mesh_min = float(rad[m].min()) * 1000.0 if m.sum() else float("nan")
    GRIPM[s] = dict(mesh_min_radial_mm=round(mesh_min, 2),
                    pen_mm=round(max(0.0, bar.shaft_radius_m * 1000.0 - mesh_min), 2),
                    contact_v=int((rad[m] < bar.shaft_radius_m + 0.002).sum()))
PLATE_GAP = EQ.plate_floor_gap_mm(bar)

# ---------------------------------------------------------------- 렌더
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


RES = {"side": (820, 980), "three": (900, 940), "front": (820, 940), "hand": (900, 640),
       "bar": (900, 700), "spine": (1000, 720)}
bp = [(-0.66, float(spec["bar_y_m"]), float(spec["bar_z_m"])),
      (0.66, float(spec["bar_y_m"]), float(spec["bar_z_m"]))]
body = [p for p in co[::9]]
if tag == "side":
    W, H = RES[tag]
    fit_camera(body + bp, float(os.environ.get("SIDE_YAW", "16.0")), 5.0, W, H, margin=0.12)
elif tag == "three":
    W, H = RES[tag]
    fit_camera(body + bp, 48.0, 10.0, W, H, margin=0.05)
elif tag == "front":
    W, H = RES[tag]
    fit_camera(body + bp, 90.0, 4.0, W, H, margin=0.05)
elif tag == "hand":
    W, H = RES[tag]
    hid = vgroup(["LeftHand"] + F5.bone_names("Left"))
    P = co[hid]
    wrist = np.asarray(POS["LeftHand"], float)
    el = np.asarray(POS["LeftForeArm"], float)
    u = (wrist - el) / (np.linalg.norm(wrist - el) + 1e-12)
    pts = list(P[::2]) + [wrist - u * 0.10, wrist - u * 0.22]
    fit_camera(pts, 40.0, 18.0, W, H, margin=0.10)
elif tag == "bar":
    W, H = RES[tag]
    pts = [p for p in body if p[2] < float(spec["bar_z_m"]) + 0.30]
    fit_camera(pts + bp, 8.0, 4.0, W, H, margin=0.05)
elif tag == "spine":
    W, H = RES[tag]
    ctr = 0.5 * (np.asarray(POS["Hips"], float) + np.asarray(POS["Spine"], float))
    pts = [p for p in body if abs(p[2] - ctr[2]) < 0.28 and abs(p[0]) < 0.16]
    fit_camera(pts, 22.0, 4.0, W, H, margin=0.06, center=ctr)
else:
    raise SystemExit("unknown tag " + tag)

sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = out
bpy.ops.render.render(write_still=True)

# ---------------------------------------------------------------- 매니페스트
meas = P4.measure(rig, D, spec)
soles = {s: round(float(POS[f"{s}Foot"][2]) * 1000.0, 1) for s in ("Left", "Right")}
rec = dict(variant=variant, tag=tag, file=out, res=[W, H], cam=CAM,
           bar=dict(axis=[round(float(x), 4) for x in bar.axis()["point"]],
                    r_mm=round(bar.shaft_radius_m * 1000, 2), mass=bar.total_mass_kg),
           plate_gap_mm=round(float(PLATE_GAP), 2), grip_mesh=GRIPM, feet=FEET, soles=soles,
           meas={k: {kk: round(float(vv), 2) for kk, vv in v.items()} if isinstance(v, dict) else v
                 for k, v in meas.items()},
           spec={k: v for k, v in spec.items() if isinstance(v, (int, float, str, list, dict))},
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items()
                   if k in ("Hips", "Spine01", "Spine", "neck", "Head", "LeftUpLeg", "LeftLeg",
                            "LeftFoot", "LeftToeBase", "LeftArm", "LeftForeArm", "LeftHand")})
with open(os.environ.get("FC_MANIFEST", f"{HERE}/_manifest_{variant}.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("REC", json.dumps(dict(variant=variant, tag=tag, bar=rec["bar"]["axis"],
                             plate_gap_mm=rec["plate_gap_mm"],
                             grip={s: GRIPM[s]["pen_mm"] for s in GRIPM}, soles=soles,
                             torso=round(float(meas["torso_incline"]), 1)),
                       ensure_ascii=False))
