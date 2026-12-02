"""build_glute_fix — 공용 리그 둔근 보정본을 **분리 저장**한다(원본 보존).

원본 `shared/formcheck_rig.blend` 는 건드리지 않는다(사용자 컨펌 전).
출력: `shared/formcheck_rig_glute_fix.blend`

내용:
  · 셰이프키 `glute_correct` — 둔근 압축(press) + 말림(roll), 가우시안 마스크
  · 드라이버 — 고관절 굴곡각(UpLeg 로컬 회전)에 자동 연동, 선 자세 0
  · 검증: rest 변형 0 · 03B/01 스쿼트 실측 · 다른 부위 불변

    PRESS=55 ROLL=15 blender -b --factory-startup -noaudio -P build_glute_fix.py
"""
import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import sys, json, os
import numpy as np
import bpy

SH = os.path.join(_ROOT, "shared")
sys.path.insert(0, SH)
import glute_deform as GD

PR = float(os.environ.get("PRESS", 55.0))
RL = float(os.environ.get("ROLL", 15.0))
SIG = float(os.environ.get("SIG", 10.0))
SRC = f"{SH}/formcheck_rig.blend"
OUT = os.environ.get("OUT", f"{SH}/formcheck_rig_glute_fix.blend")

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"][0]

info = GD.add_glute_correct(mesh, arm, press_mm=PR, roll_deg=RL, sigma_cm=SIG, value=1.0)
print("SHAPEKEY", json.dumps(info, ensure_ascii=False), flush=True)
drv = GD.install_driver(mesh, arm)
print("DRIVER", json.dumps(drv, ensure_ascii=False), flush=True)

# 셰이프키에는 '값 1' 보정이 저장되어 있어야 하고, 초기값은 0(드라이버가 구동)
me = mesh.data
basis = me.shape_keys.key_blocks["Basis"]
key = me.shape_keys.key_blocks[GD.CORRECT_KEY]
d = np.abs(np.array([v.co for v in basis.data]) - np.array([v.co for v in key.data]))
print("KEY_DELTA max_mm", round(float(d.max()) * 10, 2), "mean_mm", round(float(d.mean()) * 10, 2),
      "moved", int((d > 1e-6).sum()), flush=True)
key.value = 0.0

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SAVED", OUT)
