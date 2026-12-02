"""build_shared_rig3 — 공용 리그 rev.5: **정식 손가락 관절 리깅** 탑재본을 만든다.

v4(formcheck_rig_v4.blend)에서 출발해
  · 4지 × 3마디(근위·중위·원위) + 엄지 3본(중수골·근위·원위) = 손당 15본을 실측으로 생성
  · 캡슐 거리 + 거리 기반 연속 혼합 + 공간(복셀) 스무딩으로 웨이트
  · Armature 모디파이어를 듀얼쿼터(부피 보존)로
  · 손가락 리그 데이터를 armature 커스텀 프로퍼티 `finger_rig` 로 저장(pose_v4 가 읽는다)
으로 저장한다. 기존 v4/v2 파일은 그대로 둔다.

    blender -b --factory-startup -noaudio -P build_shared_rig3.py
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json, os, sys
import numpy as np
import bpy

HERE = _HERE
sys.path.insert(0, HERE)
import finger_rig5 as F5

SRC = os.path.join(_ROOT, "shared", "formcheck_rig_v4.blend")
OUTS = [os.path.join(_ROOT, "shared", "formcheck_rig.blend"),
        os.path.join(_ROOT, "shared", "formcheck_rig.blend")]

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]

infos = {}
for side in ("Left", "Right"):
    infos[side] = F5.build(arm, mesh, side, verbose=True)
F5.stash(arm, infos)
F5.set_preserve_volume(mesh, True)

# ---- 문서(블렌드 텍스트 블록) 갱신
def text_block(name, body):
    t = bpy.data.texts.get(name) or bpy.data.texts.new(name)
    t.clear()
    t.write(body)


text_block("README_finger_rig", """FORMCHECK 공용 리그 rev.5 — 손가락 관절 리그
──────────────────────────────────────────────
본 30개(양손): {L,R}_<pinky|ring|middle|index>_{1,2,3} · {L,R}_thumb_{meta,prox,dist}
  · 1 = 근위지골(MCP→PIP), 2 = 중위지골(PIP→DIP), 3 = 원위지골(DIP→끝)
  · 엄지 = 중수골(CMC→MCP) / 근위지골(MCP→IP) / 원위지골(IP→끝)
  · 모든 본은 {side}Hand 의 자식. 굽힘축(로컬 X)은 손바닥 법선과 손가락 축의 외적.

웨이트 방식(finger_rig5.py)
  1) 손가락 중심선·관절을 메시에서 실측 → _refine_chain 으로 튜브 중심에 재중심화
  2) 캡슐 거리로 손가락별 연속 혼합(보로노이 단절 없음) → 손목은 arc-length 블렌드로 Hand/ForeArm 보존
  3) 0.30cm 복셀 공간 스무딩(겹친 근육 섬이 같은 값으로 움직이게)
  4) Armature 모디파이어 = 듀얼쿼터(부피 보존)

포즈(pose_v4.py)
  spec["fingers"] = "relaxed_open" | "light_fist" | "bar_grip"  (또는 dict(mcp,pip,dip,t_cmc,t_mcp,t_ip,fan,tabd))
  spec["finger_scale"] = 0..1 배율
  · relaxed_open 9/13/6 · light_fist 30/42/16 · bar_grip 42/56/12 (도)
  · 이 모델은 근육/힘줄이 잘린 튜브 더미라 마디 굽힘 55°(light_fist)·73°(bar_grip)까지가
    표면 단면이 드러나지 않는 한계다(그 이상은 손가락 사이 단면이 벌어짐).

렌더(render4.py)
  · foot 컷은 발목·발끝·정강이 하부 bbox 자동 프레이밍(여유 12%)
  · hand 컷은 손 bbox 자동 프레임 + 1:1 오쏘
""")

for path in OUTS:
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print("SAVED", path)

# ---- 검증 출력
g = {v.index: 0 for v in mesh.vertices}
bones = set(b.name for b in arm.data.bones)
bad = 0
for v in mesh.vertices:
    s = sum(x.weight for x in v.groups if mesh.vertex_groups[x.group].name in bones)
    if s > 1e-4 and abs(s - 1) > 0.02:
        bad += 1
print("CHECK verts", len(mesh.vertices), "bones", len(arm.data.bones), "weight-sum off", bad,
      "preserve_volume", [m.use_deform_preserve_volume for m in mesh.modifiers if m.type == "ARMATURE"])
