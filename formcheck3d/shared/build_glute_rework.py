"""build_glute_rework — 공용 베이스 둔근 재조형·리웨이트 **작업본**을 만든다(원본 보존).

원본 `shared/formcheck_rig.blend` 는 건드리지 않는다.
출력: `shared/formcheck_rig_rework.blend`

내용:
  · sculpt  — 선 자세 둔근 뒤면을 해부 목표 외피까지 깎는다(정점 베이크, 셰이프키 없음)
  · weights — 둔근 밴드의 Hips↔UpLeg 혼합을 'anchor' 프로파일로 다시 칠한다
  · 검증 — 원본 대비 이동량, 골격·손가락·다른 부위 불변, bone weight 합 보존

    blender -b --factory-startup -noaudio -P build_glute_rework.py
    OUT=/path/other.blend blender -b ... -P build_glute_rework.py
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import sys

import numpy as np
import bpy

SH = os.path.join(_ROOT, "shared")
sys.path.insert(0, SH)
import glute_rework as GRW

SRC = os.environ.get("SRC", f"{SH}/formcheck_rig.blend")
OUT = os.environ.get("OUT", f"{SH}/formcheck_rig_rework.blend")

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]

base_co = GRW.coords_cm(mesh)
bones_before = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]

sc = GRW.sculpt(mesh, **GRW.DEFAULT_SCULPT)
rw = GRW.reweight(mesh, arm, mode="anchor")
new_co = GRW.coords_cm(mesh)

d = np.linalg.norm(new_co - base_co, axis=1)
moved = d > 1e-4
print("SCULPT", json.dumps(sc), flush=True)
print("REWEIGHT", json.dumps(rw), flush=True)
print("MOVED", int(moved.sum()), "max_cm", round(float(d.max()), 2), "mean_cm(moved)", round(float(d[moved].mean()), 2))

# 다른 부위(둔근 밖) 불변 확인: z>112(허리 위) 또는 무릎 아래
far = (base_co[:, 2] > 112) | (base_co[:, 2] < 70) | (np.abs(base_co[:, 0]) > 30)
print("FAR_MOVED", int((moved & far).sum()), "of", int(far.sum()))

# 골격 불변
bones_after = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]
print("BONES_SAME", bones_before == bones_after, len(bones_after))

# bone weight 합 보존
idx, W = GRW.weights_of(mesh)
bidx = {idx[n] for n in ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "Spine01", "Spine02")}
s = np.array([sum(w for g, w in W[i].items() if g in bidx) for i in range(len(mesh.data.vertices))])
print("BONE_WSUM min/med/max", round(float(s.min()), 3), round(float(np.median(s)), 3), round(float(s.max()), 3))

# GLUTES 마스크 기준 rest 프로파일
mask, _, _ = GRW.zone_mask(mesh)
prof = {int(z): round(float(new_co[mask & (np.abs(new_co[:, 2] - z) < 1.0), 1].max()), 2)
        for z in range(80, 110, 2) if (mask & (np.abs(new_co[:, 2] - z) < 1.0)).any()}
print("REST_PROFILE", json.dumps(prof))

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SAVED", OUT)
