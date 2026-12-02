#!/bin/sh
export LD_LIBRARY_PATH=${FC_XLIBS:-/workspace/tools/lib/usr/lib/x86_64-linux-gnu}:$LD_LIBRARY_PATH
BL=${BLENDER:-/workspace/tools/blender-4.5.17-linux-x64/blender}
cd "$(dirname "$0")" || exit 1
mkdir -p shots
DENOISE=${DENOISE:-0} $BL -b --factory-startup -noaudio -P render8.py -- specs_02.json "$1" "$2" "shots/f_$1_$2.png" "${3:-22}" 02B 2>&1 | grep -E "^REC|^COM|Error|Traceback"
