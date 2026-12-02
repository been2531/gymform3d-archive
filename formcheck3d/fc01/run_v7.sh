#!/bin/sh
# 01번 v7 컷 일괄 렌더 (A/B × side·front·foot·hand) — 단일 코어 순차
export LD_LIBRARY_PATH=${FC_XLIBS:-/workspace/tools/lib/usr/lib/x86_64-linux-gnu}:$LD_LIBRARY_PATH
BL=${BLENDER:-/workspace/tools/blender-4.5.17-linux-x64/blender}
cd "$(dirname "$0")" || exit 1
mkdir -p shots7
S=${1:-14}
for v in 01B 01A; do
  $BL -b --factory-startup -noaudio -P render7.py -- specs_v7.json $v side  shots7/f_${v}_side.png  $S 01B 2>&1 | grep -E "^REC|^COM|Error"
  $BL -b --factory-startup -noaudio -P render7.py -- specs_v7.json $v front shots7/f_${v}_front.png $S 01B 2>&1 | grep -E "^REC|^COM|Error"
  $BL -b --factory-startup -noaudio -P render7.py -- specs_v7.json $v foot  shots7/f_${v}_foot.png  12 01B 2>&1 | grep -E "^REC|^COM|Error"
  $BL -b --factory-startup -noaudio -P render7.py -- specs_v7.json $v hand  shots7/f_${v}_hand.png  14 01B 2>&1 | grep -E "^REC|^COM|Error"
  echo "DONE $v"
done
echo ALLDONE
