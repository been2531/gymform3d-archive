"""build_glute_v3 — 둔근 **단일 연속 외피(용접)** + **시상면 굴곡 드라이버** 작업본 생성.

    SRC=shared/formcheck_rig_glute_v2.blend OUT=shared/formcheck_rig_glute_v3.blend \
      blender -b --factory-startup -noaudio -P build_glute_v3.py

원본 `formcheck_rig.blend` 는 건드리지 않는다(회귀 검수 후 별도 반영).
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
import glute_squash as GS
import glute_skin as GK

SRC = os.environ.get("SRC", f"{SH}/formcheck_rig_glute_v2.blend")
OUT = os.environ.get("OUT", f"{SH}/formcheck_rig_glute_v3.blend")

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data

co0 = GRW.coords_cm(mesh)
mask0, _, _ = GRW.zone_mask(mesh)
bones0 = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]
uv0 = len(me.uv_layers)
idx, W = GRW.weights_of(mesh)
sum0 = np.array([sum(w for g, w in W[i].items()) for i in range(len(me.vertices))])
nverts0 = len(me.vertices)
report0 = GK.report(mesh)
print("REPORT_BEFORE", json.dumps(report0), flush=True)

# 1) 단일 연속 외피 — 구면 반경 외피 투영
pr = GK.project_envelope(mesh, **{k: float(os.environ.get(k.upper(), v))
                                  for k, v in GK.PARAMS.items()})
print("ENVELOPE", json.dumps(pr), flush=True)
report1 = GK.report(mesh)
print("REPORT_AFTER_ENVELOPE", json.dumps(report1), flush=True)

# 2) 경계 용접 — 24조각 → 1개 외피
wd = GK.weld_seams(mesh)
print("WELD", json.dumps(wd), flush=True)
report2 = GK.report(mesh)
print("REPORT_AFTER_WELD", json.dumps(report2), flush=True)

# 3) 시상면 굴곡 드라이버 재구성 (본은 그대로, 식만 교체)
drv = GS.add_bones(arm, mode="pitch")
print("DRIVERS", json.dumps(drv, ensure_ascii=False), flush=True)

# ---------------- 검증
co2 = GRW.coords_cm(mesh)
mask_now, _, _ = GRW.zone_mask(mesh)
print("VERTS", nverts0, "->", len(me.vertices), "UV layers", uv0, "->", len(me.uv_layers),
      "materials", [m.name for m in me.materials], flush=True)
print("BONES", len(bones0), "->", len(arm.data.bones), flush=True)
bones1 = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]
print("BONE_HEADS_UNCHANGED", all(bones0[i] == bones1[i] for i in range(len(bones0))), flush=True)

idx1, W1 = GRW.weights_of(mesh)
sum1 = np.array([sum(w for g, w in W1[i].items()) for i in range(len(me.vertices))])
# 용접으로 정점 수가 줄었으므로 원래 정점의 가중 합만 비교(원래 인덱스 유지분)
n = min(len(sum0), len(sum1))
print("WSUM max delta (first %d)" % n, round(float(np.abs(sum1[:n] - sum0[:n]).max()), 4), flush=True)

# 둔근 밖 정점 이동 — 원래 정점 인덱스 기준(용접 전 정점은 앞쪽 인덱스가 유지된다)
d = np.linalg.norm(co2[:n] - co0[:n], axis=1)
outside = ~mask0[:n]
print("OUTSIDE_MOVED", int((d[outside] > 1e-4).sum()), "max_cm",
      round(float(d[outside].max()), 5), "glute_moved", int((d[mask0[:n]] > 1e-4).sum()), flush=True)

rest = GRW.metrics(mesh, GRW.coords_cm(mesh), GRW.coords_cm(mesh), mask_now)
print("REST", json.dumps(rest), flush=True)

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SAVED", OUT, flush=True)
