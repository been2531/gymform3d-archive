#!/bin/sh
# v2 렌더 — 매트 그레이 바디 톤(shared/body_material.py) 으로 8장 재렌더.
set -e
export LD_LIBRARY_PATH=${FC_XLIBS:-/workspace/tools/lib/usr/lib/x86_64-linux-gnu}:$LD_LIBRARY_PATH
export BODY_TONE=${BODY_TONE:-matte_gray}
BL=${BLENDER:-/workspace/tools/blender-4.5.17-linux-x64/blender}
FC=$(cd "$(dirname "$0")" && pwd)
OUT=$FC/shots_v2
mkdir -p "$OUT"
cd "$FC"
run() {  # variant tag out samples
  echo "[$(date +%H:%M:%S)] render $1 $2 -> $3"
  $BL -b --factory-startup -noaudio -P render03.py -- specs_03.json "$1" "$2" "$3" "${4:-40}" 2>&1 | grep -E "BODY_TONE|REC|Error|Traceback" || true
}
run 03A lumbar "$OUT/l3_A.png" "$SAMPLES"
run 03B lumbar "$OUT/l3_B.png" "$SAMPLES"
run 03A side   "$OUT/s2_A.png" "$SAMPLES"
run 03B side   "$OUT/s2_B.png" "$SAMPLES"
run 03A front  "$OUT/f2_A.png" "$SAMPLES"
run 03B front  "$OUT/f2_B.png" "$SAMPLES"
run 03B hand   "$OUT/h4.png"   "$SAMPLES"
run 03B bar    "$OUT/barB.png" "$SAMPLES"
echo "[$(date +%H:%M:%S)] done"
ls -la "$OUT"
