"""extract_skeleton — formcheck_rig_v5.blend 에서 분절 길이·관절 위치·발 접지 기하를 실측해
`shared/skeleton.json` 으로 고정한다(1회 실행 · Blender 안에서만).

    blender -b --factory-startup -noaudio -P extract_skeleton.py

이 파일이 만드는 skeleton.json 이 `skeleton.py` 의 유일한 입력이다.
설계서 HUMAN_POSE_ARCHITECTURE.md §4.1 L1(골격 캘리브레이션)의 1단계다.
기존 `com_validator._rig_pose` 는 L1=L2=0.42, LT=0.50 근사값을 하드코딩하고 있었고
이 값이 리그 실측과 맞는지 확인된 적이 없다 — 여기서 대조해 남긴다.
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

BLEND = os.path.join(_ROOT, "shared", "formcheck_rig.blend")
OUT = os.path.join(_ROOT, "shared", "skeleton.json")

bpy.ops.wm.open_mainfile(filepath=BLEND)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
mw = mesh.matrix_world

bones = {}
for b in arm.data.bones:
    h = arm.matrix_world @ b.head_local
    t = arm.matrix_world @ b.tail_local
    bones[b.name] = dict(
        head=[round(float(x), 5) for x in h],
        length=round(float((arm.matrix_world @ b.tail_local - h).length), 5)
        if float((arm.matrix_world @ b.tail_local - h).length) < 2.0 else None,
        parent=b.parent.name if b.parent else None,
    )
# ★ b.length / tail_local 은 아마츄어 로컬 단위가 100배 섞여 있음(실측: LeftUpLeg 3850.9 vs
#   실제 0.385 m). 그래서 분절 길이는 **관절 head 위치 차이**로만 계산한다 — pose_v4 와 같은 정의다.
def _L(a, b):
    return round(float(np.linalg.norm(np.array(bones[a]["head"]) - np.array(bones[b]["head"]))), 5)

co = np.array([mw @ v.co for v in me.vertices])
idx = {g.name: g.index for g in mesh.vertex_groups}


def gverts(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return np.array([v.index for v in me.vertices
                     if any(g.group in want and g.weight > thr for g in v.groups)])


# ---- 발 접지 기하(rest 포즈 · 발바닥 최저 정점 기준)
feet = {}
for s in ("Left", "Right"):
    ids = gverts([f"{s}Foot", f"{s}ToeBase"])
    F = co[ids]
    zmin = float(F[:, 2].min())
    sole = F[F[:, 2] < zmin + 0.004]          # 바닥에 닿는 정점(1mm 이내)
    ankle = np.array(bones[f"{s}Foot"]["head"])
    heel = float(sole[:, 1].max())            # +Y = 뒤
    toe = float(sole[:, 1].min())
    # 발바닥 평면 기울기 — 오른발은 rest 에서 이미 ~2° 기울어져 있다(02°). 해석 sole 모델이 이 기울기를
    # 모르면 좌우 레벨링이 높이만 맞추고 평면은 못 맞춘다(실측: 오른 발끝만 접지).
    hz = F[F[:, 1] > ankle[1] + 0.03][:, 2]
    tz = F[F[:, 1] < ankle[1] - 0.12][:, 2]
    sole_pitch = math.degrees(math.atan2(float(hz.mean() - tz.mean()), float(heel - toe))) \
        if len(hz) and len(tz) else 0.0
    feet[s] = dict(
        ankle=[round(float(x), 5) for x in ankle],
        sole_z=round(zmin, 5),
        heel_y=round(heel, 5), toe_y=round(toe, 5),
        heel_behind_ankle_m=round(heel - float(ankle[1]), 5),
        toe_ahead_ankle_m=round(float(ankle[1]) - toe, 5),
        sole_len_m=round(heel - toe, 5),
        width_m=round(float(sole[:, 0].max() - sole[:, 0].min()), 5),
        n_sole=int(len(sole)),
        x_mid=round(float(0.5 * (sole[:, 0].min() + sole[:, 0].max())), 5),
        sole_pitch_deg=round(float(sole_pitch), 2),
    )

# ---- T-포즈 기준 어깨 폭·손바닥 두께
sh_gap = float(abs(bones["LeftArm"]["head"][0] - bones["RightArm"]["head"][0]))

SEG = {}
for s in ("Left", "Right"):
    SEG[f"{s}_thigh"] = _L(f"{s}UpLeg", f"{s}Leg")
    SEG[f"{s}_shank"] = _L(f"{s}Leg", f"{s}Foot")
    SEG[f"{s}_upperarm"] = _L(f"{s}Arm", f"{s}ForeArm")
    SEG[f"{s}_forearm"] = _L(f"{s}ForeArm", f"{s}Hand")
    SEG[f"{s}_foot"] = round(float(feet[s]["sole_len_m"]), 5)
SEG["neck_hips"] = _L("Hips", "neck")
SEG["head_top"] = round(float(co[:, 2].max() - bones["Hips"]["head"][2]), 5)

out = dict(
    schema="skeleton/formcheck_rig_v5",
    source=os.path.basename(BLEND),
    units="m",
    axes="+X 왼쪽, +Y 뒤, +Z 위 (com_validator 와 동일)",
    note="Blender rest 포즈에서 1회 추출. 대표값(L/R 평균)은 skeleton.py 가 쓴다.",
    bones=bones,
    segments=SEG,
    segments_rep=dict(
        thigh=round(0.5 * (SEG["Left_thigh"] + SEG["Right_thigh"]), 5),
        shank=round(0.5 * (SEG["Left_shank"] + SEG["Right_shank"]), 5),
        upperarm=round(0.5 * (SEG["Left_upperarm"] + SEG["Right_upperarm"]), 5),
        forearm=round(0.5 * (SEG["Left_forearm"] + SEG["Right_forearm"]), 5),
        foot=round(0.5 * (SEG["Left_foot"] + SEG["Right_foot"]), 5),
    ),
    asym_mm=dict(
        shank=round((SEG["Right_shank"] - SEG["Left_shank"]) * 1000, 1),
        thigh=round((SEG["Right_thigh"] - SEG["Left_thigh"]) * 1000, 1),
    ),
    feet=feet,
    shoulder_width_m=round(sh_gap, 5),
    com_validator_assumption=dict(L1_thigh=0.42, L2_shank=0.42, LT_torso=0.50),
    com_validator_check=None,
)

ass = out["com_validator_assumption"]
rep = out["segments_rep"]
out["com_validator_check"] = dict(
    thigh_err_mm=round((rep["thigh"] - ass["L1_thigh"]) * 1000, 1),
    shank_err_mm=round((rep["shank"] - ass["L2_shank"]) * 1000, 1),
    torso_err_mm=round((SEG["neck_hips"] - ass["LT_torso"]) * 1000, 1),
    pass_5mm=bool(abs(rep["thigh"] - 0.42) <= 0.005 and abs(rep["shank"] - 0.42) <= 0.005),
)

with open(OUT, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("SKEL", json.dumps({k: out[k] for k in ("segments_rep", "asym_mm", "shoulder_width_m",
                                            "com_validator_check")}, ensure_ascii=False))
print("FEET", json.dumps(feet, ensure_ascii=False))
print("WROTE", OUT)
