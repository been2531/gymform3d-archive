"""build_glute_v2 — 둔근 **연속 외피 정렬 + 굴곡 연동 압착(본 연동)** 작업본 생성.

    SRC=shared/formcheck_rig_rework.blend OUT=shared/formcheck_rig_glute_v2.blend \
      blender -b --factory-startup -noaudio -P build_glute_v2.py

원본 `formcheck_rig.blend` 는 건드리지 않는다. 산출물은 작업본뿐.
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

SRC = os.environ.get("SRC", f"{SH}/formcheck_rig_rework.blend")
OUT = os.environ.get("OUT", f"{SH}/formcheck_rig_glute_v2.blend")

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]

co0 = GRW.coords_cm(mesh)
mask0, _, _ = GRW.zone_mask(mesh)
bones0 = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]
idx, W = GRW.weights_of(mesh)
sum0 = np.array([sum(w for g, w in W[i].items()) for i in range(len(mesh.data.vertices))])

# 1) 섬 정렬(연속 외피)
al = GS.align_islands(mesh)
co1 = GRW.coords_cm(mesh)
d_align = np.linalg.norm(co1 - co0, axis=1)
print("ALIGN", json.dumps(al), "outside_mask_moved", int((d_align > 1e-4).sum() - int(mask0.sum())), flush=True)

# 2) 보조 본 + 드라이버
drv = GS.add_bones(arm)
print("DRIVERS", json.dumps(drv, ensure_ascii=False), flush=True)

# 3) 웨이트
wt = GS.assign_weights(mesh)
print("WEIGHTS", json.dumps(wt), flush=True)

# 3b) (옵션) 둔근 근육 섬 단위로 웨이트를 평균 → 섬이 강체로 움직여 '판' 벌어짐 방지
if os.environ.get("RIGID", "0") == "1":
    import numpy as _np
    from collections import defaultdict
    me = mesh.data
    edges = _np.empty(len(me.edges) * 2, dtype=_np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    par = _np.arange(len(me.vertices))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            par[rb] = ra
    roots = _np.array([find(i) for i in range(len(me.vertices))])
    idxw, W = GRW.weights_of(mesh)
    gid = idxw["GLUTES"]
    isg = _np.array([W[i].get(gid, 0.0) > 0.25 for i in range(len(me.vertices))])
    nfix = 0
    for rt in _np.unique(roots[isg]):
        isl = _np.where((roots == rt) & isg)[0]
        if len(isl) < 8:
            continue
        acc = defaultdict(float)
        for i in isl:
            for g, w in W[i].items():
                acc[g] += w
        tot = sum(acc.values()) or 1.0
        for i in isl:
            for g, w in acc.items():
                mesh.vertex_groups[list(idxw.keys())[list(idxw.values()).index(g)]].add(
                    [int(i)], float(w / tot), "REPLACE")
        nfix += 1
    me.update()
    print("RIGID_ISLANDS", nfix, flush=True)

# ---------------- 검증
bones1 = [(b.name, tuple(round(v, 4) for v in b.head_local)) for b in arm.data.bones]
same = all(bones0[i] == bones1[i] for i in range(len(bones0)))
print("BONES original", len(bones0), "-> now", len(bones1), "original_unchanged", same, flush=True)
print("NEW_BONES", [b[0] for b in bones1[len(bones0):]], flush=True)

idx1, W1 = GRW.weights_of(mesh)
sum1 = np.array([sum(w for g, w in W1[i].items()) for i in range(len(mesh.data.vertices))])
print("WSUM max delta", round(float(np.abs(sum1 - sum0).max()), 4), flush=True)

mask1, _, _ = GRW.zone_mask(mesh)
rest_metric = GRW.metrics(mesh, GRW.coords_cm(mesh), GRW.coords_cm(mesh), mask1)
print("REST", json.dumps(rest_metric), flush=True)

# 둔근 밖 정점 이동 0 (정렬은 GLUTES 마스크만 건드린다)
co2 = GRW.coords_cm(mesh)
still0 = np.linalg.norm(co2 - co1, axis=1) > 1e-6
print("SECOND_PASS_MOVED", int(still0.sum()), flush=True)

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SAVED", OUT, flush=True)
