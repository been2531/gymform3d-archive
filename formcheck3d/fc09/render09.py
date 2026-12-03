"""render09 — 09번 RDL 컷 렌더. 공용 `shared/render_hold.py` 를 그대로 실행하는 얇은 래퍼.

    blender -b --factory-startup -noaudio -P render09.py -- specs_09.json <variant> <tag> <out.png> [samples] [frame_variant] [view]

빠진 인자는 samples 40 · frame_variant=variant · view "full" 로 채운다.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:]
argv = list(argv) + [""] * max(0, 7 - len(argv))
argv[4] = argv[4] or "40"
argv[5] = argv[5] or argv[1]
argv[6] = argv[6] or os.environ.get("FC_VIEW", "full")
sys.argv = sys.argv[:sys.argv.index("--") + 1] + argv
runpy.run_path(os.path.join(HERE, "..", "shared", "render_hold.py"), run_name="__main__")
