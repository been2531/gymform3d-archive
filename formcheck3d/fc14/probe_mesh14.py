"""probe_mesh14 — 마네킹 메시 실측(머리 bbox·얼굴 앞면·바 여유). Blender 필요.

    blender -b --factory-startup -noaudio -P fc14/probe_mesh14.py -- <specs.json> <variant>
"""
import sys
import json
import os

import numpy as np
import bpy

HERE = "/workspace/work/avsb/fc14"
sys.path.insert(0, HERE)
sys.path.insert(0, "/workspace/work/avsb/shared")
sys.path.insert(0, "/workspace/work/avsb/fc01")
import pose_bl as PB
import pose_v4 as P4
import spine as SP
import skeleton as SK

argv = sys.argv[sys.argv.index("--") + 1:]
specs_path, variant = argv[0], argv[1]

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
spec = dict(json.load(open(specs_path))[variant]["spec"])

sk = SK.load()
rig = P4.make_rig(arm)
D = P4.solve(rig, spec)
D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
rig.apply(D, root_shift=np.asarray(spec.get("_shift", [0, 0, 0]), float))
bpy.context.view_layer.update()

dg = bpy.context.evaluated_depsgraph_get()
ev = mesh.evaluated_get(dg)
m2 = ev.to_mesh()
co = np.array([mesh.matrix_world @ v.co for v in m2.vertices])
ev.to_mesh_clear()


def grp(names, thr=0.5):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


out = {}
for name, names in (("head", ["Head"]), ("neck", ["neck"]), ("torso", ["Spine", "Spine01", "Spine02"]),
                    ("lats", ["LATS"]), ("biceps", ["BICEPS"])):
    ii = grp(names)
    if not ii:
        out[name] = None
        continue
    P = co[ii]
    out[name] = dict(n=len(ii),
                     min=[round(float(v) * 1000, 1) for v in P.min(0)],
                     max=[round(float(v) * 1000, 1) for v in P.max(0)])
# 얼굴 앞면: 머리 정점 중 z 밴드별 최소 y
if out.get("head"):
    ii = grp(["Head"])
    P = co[ii]
    zs = P[:, 2]
    bands = {}
    for z0 in np.arange(np.floor(zs.min() * 20) / 20, zs.max(), 0.02):
        sel = (zs >= z0) & (zs < z0 + 0.02)
        if sel.sum() < 5:
            continue
        bands[round(float(z0) * 1000)] = round(float(P[sel][:, 1].min()) * 1000, 1)
    out["front_y_by_z"] = bands
out["pos"] = {k: [round(float(x) * 1000, 1) for x in np.asarray(v, float)]
              for k, v in rig.pos.items() if k in ("Head", "neck", "LeftArm", "RightArm", "LeftHand", "RightHand", "Hips")}
print("PROBE", json.dumps(out, ensure_ascii=False))
