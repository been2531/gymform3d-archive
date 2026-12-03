"""build_pad_cloud — 둔근 접지면 **점 구름**을 리그에서 뽑아 공용 JSON 으로 저장한다.

포즈 솔버(`eval04`, 순수 numpy)가 "연부가 패드에 눌린 뒤의 접지" 를 Blender 없이 예측하려면
둔근 표면의 실제 좌표가 필요하다. 골격 오프셋 상수 하나로는 살의 분포를 알 수 없다.

저장 형식 (`shared/pad_cloud_glute.json`):
  hip_mid : rest 선 자세의 0.5(LeftUpLeg.head + RightUpLeg.head) 월드(m)
  verts   : rest 좌표 − hip_mid (m) — **Hips 회전(q)으로 돌려** 앵커에 더하면 포즈 좌표가 된다
  weights : GLUTES 정점 가중치(>0.35 마스크만)
  note    : 어느 blend 에서 뽑았는지

    blender -b --factory-startup -noaudio -P build_pad_cloud.py
"""
import json
import os

import numpy as np
import bpy

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig_glute_v3.blend")
OUT = os.environ.get("OUT", "/workspace/work/avsb/shared/pad_cloud_glute.json")
bpy.ops.wm.open_mainfile(filepath=BLEND)
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
gi = idx["GLUTES"]
gw = np.zeros(len(me.vertices))
for v in me.vertices:
    for g in v.groups:
        if g.group == gi:
            gw[v.index] = g.weight
mask = gw > 0.35
co = np.array([mesh.matrix_world @ v.co for v in me.vertices], float)

mw = np.array(arm.matrix_world, float)
heads = []
for n in ("LeftUpLeg", "RightUpLeg"):
    b = arm.data.bones[n]
    heads.append((mw @ np.array([b.head_local[0], b.head_local[1], b.head_local[2], 1.0]))[:3])
hip_mid = 0.5 * (heads[0] + heads[1])
rel = co[mask] - hip_mid

# 표면만 남긴다 — 정점 3,841 개 전부 저장해도 60 KB 수준이라 그대로 쓴다.
payload = dict(schema="pad_cloud/v1", region="GLUTES", blend=os.path.basename(BLEND),
               hip_mid=[round(float(x), 6) for x in hip_mid],
               n=int(len(rel)),
               verts=[[round(float(x), 6) for x in p] for p in rel],
               weights=[round(float(w), 3) for w in gw[mask]])
json.dump(payload, open(OUT, "w"))
print("WROTE", OUT, "n", len(rel), "size_kb", round(os.path.getsize(OUT) / 1024, 1))
print("rel y range cm", round(float(rel[:, 1].min()) * 100, 2), round(float(rel[:, 1].max()) * 100, 2),
      "z", round(float(rel[:, 2].min()) * 100, 2), round(float(rel[:, 2].max()) * 100, 2))
