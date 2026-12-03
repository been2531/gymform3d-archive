#!/bin/sh
# 08번 최종 컷 — 공용 렌더러(fc08/render08.py → shared/render_hold.py)
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
# SIDE_YAW 30 → 56 (2026-12-03): 30° 에서는 앞쪽 전완·바 판이 BICEPS 를 덮었다.
# 42/50/56/70 실측 비교 후 56 — 양팔 이두가 다 보이고(A 의 팔꿈치 전방 이동도 읽힌다) 바가 프레임 안에 남는다.
export DENOISE=${DENOISE:-0} SIDE_YAW=${SIDE_YAW:-56}
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
S=${FC_SAMPLES:-44}
cd "$(dirname "$0")"
for v in 08A_bottom 08A_top 08B_bottom 08B_top; do
  $BL -b --factory-startup -noaudio -P render08.py -- specs_08.json $v side shots/s$v.png $S || exit 1
done
$BL -b --factory-startup -noaudio -P render08.py -- specs_08.json 08B_top three shots/t08B_top.png $S || exit 1
$BL -b --factory-startup -noaudio -P render08.py -- specs_08.json 08B_top hand  shots/hand08B_top.png $S || exit 1
python3 compose08.py
