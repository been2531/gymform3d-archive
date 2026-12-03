"""toolpaths — 외부 바이너리 경로 해석 (절대경로 하드코딩 없이).

우선순위: 환경변수 → PATH → 저장소 기준 `../../bin/<name>`(이 작업환경의 ffmpeg 위치)
→ `../bin/<name>` → 이름 그대로. 어느 환경에서도 `FFMPEG=/usr/bin/ffmpeg` 처럼 덮어쓸 수 있다.

tierlist/toolpaths.py 와 같은 규칙이다(avsb는 tierlist 디렉터리 유무와 무관하게 동작해야 한다).
"""

from __future__ import annotations

import os
import shutil

_HERE = os.path.dirname(os.path.abspath(__file__))


def find_tool(name: str, env: str | None = None) -> str:
    p = os.environ.get(env or name.upper())
    if p:
        return p
    p = shutil.which(name)
    if p:
        return p
    for cand in (os.path.join(_HERE, "..", "..", "bin", name),
                 os.path.join(_HERE, "..", "bin", name)):
        cand = os.path.normpath(cand)
        if os.path.exists(cand):
            return cand
    return name
