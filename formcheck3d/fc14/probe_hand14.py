"""probe_hand14 — 메시 손가락별 손–봉 간격 실측 + 손가락별 굽힘 스케일 이분 탐색. Blender 필요.

    blender -b -P fc14/probe_hand14.py -- fc14/specs_14.json 14A [sweep|--]

sweep: 손가락마다 메시 최소 간격이 target(0.8 mm)에 오는 finger_scale 을 이분 탐색해 출력한다.
'--' 이면 specs 의 finger_scale 그대로 한 번만 잰다.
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
mode = argv[2] if len(argv) > 2 else "--"

BLEND = os.environ.get("FC_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
bpy.ops.wm.open_mainfile(filepath=BLEND)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = bpy.data.objects.get("char1") or [o for o in bpy.data.objects if o.type == "MESH"][0]
me = mesh.data
idx = {g.name: g.index for g in mesh.vertex_groups}
BASE_SPEC = dict(json.load(open(specs_path))[variant]["spec"])
sk = SK.load()
BAR = np.array([0.0, float(BASE_SPEC.get("bar_y", 0.0)), float(BASE_SPEC.get("bar_z_m", 2.4))])
R = 0.016
NAMES = ("index", "middle", "ring", "pinky", "thumb")


def grp(names, thr=0.4):
    want = {idx[n] for n in names if n in idx}
    return [v.index for v in me.vertices
            if any(g.group in want and g.weight > thr for g in v.groups)]


GROUPS = {"palm": ["LeftHand"], "thumb": ["L_thumb_meta", "L_thumb_prox", "L_thumb_dist"]}
for f in ("index", "middle", "ring", "pinky"):
    GROUPS[f] = [f"L_{f}_{k}" for k in (1, 2, 3)] + [f"L_{f}_4"]
VIDX = {k: grp(v) for k, v in GROUPS.items()}
RIG = P4.make_rig(arm)


def measure(scale):
    spec = dict(BASE_SPEC)
    spec["finger_scale"] = dict(scale) if isinstance(scale, dict) else float(scale)
    D = P4.solve(RIG, spec)
    D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
    RIG.apply(D, root_shift=np.asarray(spec.get("_shift", [0, 0, 0]), float))
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m2 = ev.to_mesh()
    co = np.array([mesh.matrix_world @ v.co for v in m2.vertices])
    ev.to_mesh_clear()
    out = {}
    for name, ii in VIDX.items():
        P = co[ii]
        dd = np.sqrt((P[:, 1] - BAR[1]) ** 2 + (P[:, 2] - BAR[2]) ** 2)
        out[name] = dict(gap=round((float(dd.min()) - R) * 1000, 2), inside=int((dd < R).sum()))
    return out


if mode == "sweep":
    cur = {n: 1.05 for n in NAMES}
    for name in NAMES:
        lo, hi = 0.45, 1.30
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            s = dict(cur)
            s[name] = mid
            g = measure(s)[name]["gap"]
            if g > 0.8:          # 아직 뜼다 → 더 굽힌다(스케일 ↑)
                lo = mid
            else:
                hi = mid
        cur[name] = round(0.5 * (lo + hi), 3)
        print("SCALE", name, cur[name], measure(cur)[name])
    res = measure(cur)
    print("FINAL", json.dumps(cur), json.dumps(res))
elif mode == "scan":
    cur = dict(json.loads(argv[3]))
    finger = argv[4]
    for v in json.loads(argv[5]):
        s = dict(cur)
        s[finger] = float(v)
        print("SCAN", finger, v, measure(s)[finger])
else:
    print("HAND", json.dumps(measure(BASE_SPEC.get("finger_scale", 1.0))))
