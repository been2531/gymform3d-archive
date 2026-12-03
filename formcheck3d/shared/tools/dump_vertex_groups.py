"""dump_vertex_groups — char1 메시의 **실제 버텍스 그룹 이름**을 JSON 으로 박제한다.

왜: `hl`(하이라이트) 은 `render0X.py` 에서
        idx = {g.name: g.index for g in mesh.vertex_groups}
        want = {idx[n] for n in names if n in idx}     # ← 없는 이름은 조용히 버려진다
로 적용된다. 그래서 DB 에 `Left_QUADS` 대신 `QUADS` 라고 적어 두면 **에러 없이 점등만 사라진다**.
Blender 없이 도는 테스트가 이 이름들을 검사하려면 blend 밖에 이름 목록이 있어야 한다.

사용(Blender 안에서 1회):
    LD_LIBRARY_PATH=/workspace/tools/lib/usr/lib/x86_64-linux-gnu \\
    /workspace/tools/blender-4.5.17-linux-x64/blender -b -noaudio --factory-startup \\
        --python work/avsb/shared/tools/dump_vertex_groups.py

출력: work/avsb/shared/char1_vertex_groups.json
"""
# Blender 전용 스크립트 (bpy 필요). shared/pose_catalog.py 는 이 파일을 읽기만 한다.
import json
import os
import sys
import time

import bpy

BLEND = os.environ.get("FC_RIG_BLEND", "/workspace/work/avsb/shared/formcheck_rig.blend")
OUT = os.environ.get("FC_VGROUP_OUT", "/workspace/work/avsb/shared/char1_vertex_groups.json")
MESH_NAME = os.environ.get("FC_MESH_NAME", "char1")

# 이름 → 해부 계열. 여기 없는 이름이 나오면 테스트가 '미분류'로 알린다(조용히 넘기지 않는다).
SEGMENTS = {"Hips", "Spine", "Spine01", "Spine02", "neck", "Head", "head_end", "headfront",
            "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
            "RightShoulder", "RightArm", "RightForeArm", "RightHand",
            "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
            "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"}
PATCH_SUFFIX = ("QUADS", "HAMSTRINGS", "ADDUCTORS", "CALF", "ACHILLES", "PATELLAR", "FOREFOOT",
                "HIP", "KNEE")
PATCH_GLOBAL = {"GLUTES", "ERECTOR_SPINAE", "CORE", "GluteSq_L", "GluteSq_R",
                "PECS_STERNAL", "PECS_CLAVICULAR", "LATS", "DELT_ANT", "DELT_LAT", "DELT_POST",
                "TRICEPS", "BICEPS", "TRAPS_UPPER", "TRAPS_MID_LOW", "GLUTE_MED",
                "FOREARM_FLEX", "RHOMBOIDS", "SERRATUS", "ROTATOR_CUFF"}
FINGER_PREFIX = ("L_", "R_")


def family(name):
    if name in SEGMENTS:
        return "segment"
    if name in PATCH_GLOBAL:
        return "patch"
    if any(name == f"Left_{s}" or name == f"Right_{s}" for s in PATCH_SUFFIX):
        return "patch"
    if name.startswith(FINGER_PREFIX):
        return "finger"
    if name == "JOINT_SMOOTH":
        return "helper"
    return "unclassified"


def main():
    bpy.ops.wm.open_mainfile(filepath=BLEND)
    mesh = bpy.data.objects.get(MESH_NAME)
    if mesh is None:
        mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]
    names = sorted(g.name for g in mesh.vertex_groups)
    fams = {}
    for n in names:
        fams.setdefault(family(n), []).append(n)
    data = {
        "schema": "char1_vertex_groups/v1",
        "note": "char1 메시의 실제 버텍스 그룹. `hl` 의 red/green 이름은 반드시 이 목록 안에 있어야 한다(없으면 렌더에서 조용히 무시된다).",
        "source": {
            "blend": BLEND,
            "blend_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(BLEND))),
            "object": mesh.name,
            "blender": bpy.app.version_string,
            "dumped_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script": "shared/tools/dump_vertex_groups.py",
        },
        "count": len(names),
        "vertices": len(mesh.data.vertices),
        "groups": names,
        "families": {k: v for k, v in sorted(fams.items())},
    }
    with open(OUT, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("WROTE", OUT, len(names), "groups", {k: len(v) for k, v in fams.items()})
    if fams.get("unclassified"):
        print("WARN unclassified:", fams["unclassified"])


main()
