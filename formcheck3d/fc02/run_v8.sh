#!/bin/sh
# 02번 컷 일괄 렌더 (A/B × front·side·legs·foot·hand) — 단일 코어 순차
export LD_LIBRARY_PATH=/workspace/tools/lib/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
cd /workspace/work/avsb/fc02 || exit 1
mkdir -p shots
S=${1:-16}
TAGS=${2:-"front side legs foot hand"}
for v in 02B 02A; do
  for t in $TAGS; do
    $BL -b --factory-startup -noaudio -P render8.py -- specs_02.json $v $t shots/f_${v}_${t}.png $S 02B 2>&1 | grep -E "^REC|^COM|Error|Traceback"
  done
  echo "DONE $v"
done
echo ALLDONE
