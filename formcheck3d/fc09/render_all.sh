#!/bin/sh
# 09번 최종 컷 — 공용 렌더러(fc09/render09.py → shared/render_hold.py)
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export DENOISE=${DENOISE:-0} SIDE_YAW=${SIDE_YAW:-30}
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
S=${FC_SAMPLES:-44}
cd "$(dirname "$0")"
for v in 09A_bottom 09B_bottom; do
  $BL -b --factory-startup -noaudio -P render09.py -- specs_09.json $v side  shots/s$v.png $S || exit 1
  $BL -b --factory-startup -noaudio -P render09.py -- specs_09.json $v three shots/t$v.png $S || exit 1
done
$BL -b --factory-startup -noaudio -P render09.py -- specs_09.json 09B_bottom hand shots/hand09B_bottom.png $S || exit 1
python3 compose09.py
