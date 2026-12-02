"""probe_pose2 — 02번(전두면) 리그에 포즈를 **적용만** 하고 메시를 실측한다(렌더 없음).

`render6.py` 와 같은 rig·같은 pose_v4·같은 com_validator 를 쓰되 Cycles 렌더를 건너뛴다.
→ 공용 솔버(balance.py)가 낸 각도를 실제 메시에서 검증하는 **폐루프 검수**용.
   (건조 단계: 솔버는 해석 골격, 검수는 실제 메시 — 둘이 벌어지면 렌더 전에 잡는다.)

    blender -b --factory-startup -noaudio -P probe_pose.py -- <specs.json> <variant> [out.json]

출력(JSON 한 줄):
    leveled_spec, heel_mm, toe_mm, ground_mm, meas(해부 각도), joints, com(com_validator 판정),
    patches(접지 패치별 AP/좌우·점수), symmetry(좌우 발 접지 높이차)
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import math
import sys

import numpy as np
import bpy

HERE = _HERE
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(_ROOT, "shared"))
sys.path.insert(0, os.path.join(_ROOT, "fc01"))
import pose_v4 as P4          # noqa: E402
import frontal_pose as FP     # noqa: E402
import com_validator as CV    # noqa: E402
import finger_rig5 as F5      # noqa: E402
from foot_level import solve_level   # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant = argv[0], argv[1]
out_path = argv[2] if len(argv) > 2 else None

BLEND = os.path.join(_ROOT, "shared", "formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}

SP = json.load(open(specs_path))
spec = dict(SP[variant])


def all_co():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    mw = mesh.matrix_world
    co = np.array([mw @ v.co for v in m2.vertices])
    ev.to_mesh_clear()
    return co


def gverts(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


_FOOT = {s: gverts([f"{s}Foot", f"{s}ToeBase"]) for s in ("Left", "Right")}


def pose_apply(sp):
    r = P4.make_rig(arm)
    r.apply(FP.solve(r, sp))
    bpy.context.view_layer.update()
    return r


def feet_probe(sp):
    r = pose_apply(sp)
    c = all_co()
    out = {}
    for s in ("Left", "Right"):
        A = c[_FOOT[s]]
        ay = float(r.pos[f"{s}Foot"][1])
        heel = A[A[:, 1] > ay + 0.020]     # 렌더(render7)와 같은 경계 — 두 곳이 다른 값을 내면 자기보정이 어긏난다
        toe = A[A[:, 1] < ay - 0.12]
        out[s] = dict(heel=float(heel[:, 2].min()) if len(heel) else None,
                      toe=float(toe[:, 2].min()) if len(toe) else None,
                      zmin=float(A[:, 2].min()))
    return out


def level_feet(sp, **_kw):
    """오른발 높이(shin_R)만 메시에서 한 번 더 맞춘다 — 발바닥 기울기(ankle_R)는 리그 상수(-2°)로 고정.

    · ankle_R 을 메시에서 재면 '접지 정점 선택'이 불연속이라 반복이 진동했다(실측 47.9° → 한쪽 뒤꿈치만 9 mm).
      기울기는 리그의 고정 성질이므로 solve_01/balance 가 ankle-2° 로 준 값을 그대로 쓴다.
    · 높이(zmin)는 단조·매끄러워서 정강이 각으로 수렴한다. 해석 sole 모델은 발바닥이 직선이라
      메시의 둥근 발바닥과 5 mm 정도 벌어질 수 있어, 마지막 보정은 메시에서 한다.
    """
    sp = dict(sp)
    base_shin = float(sp.get("shin", 0.0))
    sh = float(sp.get("shin_R", base_shin))
    log = []
    for _ in range(6):
        q = feet_probe(dict(sp, shin_R=sh))
        if q["Left"]["zmin"] is None or q["Right"]["zmin"] is None:
            break
        gap = q["Right"]["zmin"] - q["Left"]["zmin"]
        log.append(dict(gap_mm=round(gap * 1000, 2), shin_R=round(sh, 3),
                        ankle_R=round(float(sp.get("ankle_R", 0.0)), 3)))
        if abs(gap) < 4e-4:
            break
        sh = max(base_shin - 6.0, min(base_shin + 6.0,
                                      sh - 0.8 * math.degrees(gap / max(0.39 * abs(math.sin(math.radians(sh))), 1e-6))))
    sp["shin_R"] = sh
    return sp, log


spec, level_log = level_feet(spec)

rig = pose_apply(spec)
co = all_co()
zmin = float(co[:, 2].min())
POS = {k: np.array(v) + np.array([0, 0, -zmin]) for k, v in rig.pos.items()}
co = co - np.array([0, 0, zmin])

meas = P4.measure(rig, FP.solve(rig, spec), spec)

# ---- 접지 패치(렌더와 같은 규칙: z<6mm)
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

hands, feet = {}, {}
for s in ("Left", "Right"):
    ids = gverts([f"{s}Hand"] + F5.bone_names(s))
    if ids:
        hands[s] = co[ids].mean(0)
    ids = gverts([f"{s}Foot", f"{s}ToeBase"])
    if ids:
        feet[s] = co[ids].mean(0)
top = co[co[:, 2] > co[:, 2].max() - 0.015].mean(0)

COM = CV.evaluate(POS, GROUPS, mode=mode, hands=hands, feet=feet, head_top=top,
                  reference=REF, ap_tolerance_mm=float(spec.get("com_tol_mm", 30.0)),
                  min_margin_mm=float(spec.get("com_min_margin_mm", 10.0)),
                  load=spec.get("load"), body_mass_kg=float(spec.get("body_mass_kg", 75.0)))

# ---- 뒤꿈치 띄움(왼발: 발목 뒤쪽 정점 최저 z), 발끝 접지
heel_gap = toe_gap = None
ay = float(POS["LeftFoot"][1])
A = co[_FOOT["Left"]]
heel = A[A[:, 1] > ay + 0.03]
toe = A[A[:, 1] < ay - 0.12]
if len(heel):
    heel_gap = float(heel[:, 2].min())
if len(toe):
    toe_gap = float(toe[:, 2].min())

sym = {}
heels = {}
for s in ("Left", "Right"):
    sym[s] = round(float(co[_FOOT[s]][:, 2].min()) * 1000, 2)
    A_ = co[_FOOT[s]]
    ay_ = float(POS[f"{s}Foot"][1])
    hh = A_[A_[:, 1] > ay_ + 0.02]
    heels[s] = round(float(hh[:, 2].min()) * 1000, 2) if len(hh) else None

rec = dict(variant=variant, leveled_spec=spec, level_log=level_log,
           heel_mm=None if heel_gap is None else round(heel_gap * 1000, 1),
           toe_mm=None if toe_gap is None else round(toe_gap * 1000, 1),
           feet_min_z_mm=sym, feet_heel_z_mm=heels, meas=meas, com=COM,
           joints={k: [round(float(x), 4) for x in v] for k, v in POS.items() if k in (
               "Hips", "Spine", "neck", "Head", "LeftUpLeg", "LeftLeg", "LeftFoot",
               "RightUpLeg", "RightLeg", "RightFoot", "LeftArm", "LeftForeArm", "LeftHand")})
print("PROBE " + json.dumps(rec, ensure_ascii=False))
if out_path:
    with open(out_path, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
