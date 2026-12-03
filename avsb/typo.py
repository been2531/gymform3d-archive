"""typo — @formcheck.ink 브랜드 타이포 (대문자 헤비 산세리프 · 오렌지 액센트).

**단일 소스는 `tierlist/typo.py`** 다. 저장소에 있으면 그 파일을 그대로 로드해 쓰고,
`tierlist/` 모듈이 아직 main 에 없는 동안(PR #6 대기)만 `avsb/_typo_fallback.py` 사본으로
동작한다. 폰트는 같은 OFL 파일(Archivo Black, Montserrat Black/Bold/SemiBold/Medium)이다.

사용:
    import typo
    typo.draw_text(c, "WHICH REP", x, y, name="display", size=94, tracking=-1)
    typo.measure("black", 34, "ANSWER B")
"""

from __future__ import annotations

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_SHARED = os.path.normpath(os.path.join(_HERE, "..", "tierlist", "typo.py"))


def _load_shared():
    """tierlist/typo.py 를 별도 모듈 이름으로 로드한다(패키지 오염 없이)."""
    if not os.path.exists(_SHARED):
        return None
    spec = importlib.util.spec_from_file_location("_avsb_tierlist_typo", _SHARED)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:                                        # noqa: BLE001
        return None
    # 공유 모듈이 자기 폰트를 못 찾으면(부분 체크아웃) avsb/fonts 사본을 쓰게 한다
    if not os.path.exists(mod.FONTS.get("display", "")):
        if os.path.isdir(os.path.join(_HERE, "fonts")):
            mod.FONT_DIR = os.path.join(_HERE, "fonts")
            mod.F2 = os.path.join(_HERE, "fonts")
            mod.FONTS.update({
                "display": os.path.join(_HERE, "fonts", "ArchivoBlack-Regular.ttf"),
                "black": os.path.join(_HERE, "fonts", "Montserrat-Black.ttf"),
                "bold": os.path.join(_HERE, "fonts", "Montserrat-Bold.ttf"),
                "semi": os.path.join(_HERE, "fonts", "Montserrat-SemiBold.ttf"),
                "medium": os.path.join(_HERE, "fonts", "Montserrat-Medium.ttf"),
            })
            mod._cache.clear()
        else:
            return None
    return mod


_shared = _load_shared()

if _shared is not None:
    SOURCE = os.path.relpath(_SHARED, _HERE)
    FONT_DIR, F2, FONTS = _shared.FONT_DIR, _shared.F2, _shared.FONTS
    WHITE, DIM, ORANGE, HOT = _shared.WHITE, _shared.DIM, _shared.ORANGE, _shared.HOT
    font = _shared.font
    measure = _shared.measure
    draw_text = _shared.draw_text
    _draw_str = _shared._draw_str
    draw_round_rect = _shared.draw_round_rect
    draw_pill = _shared.draw_pill
else:                                                        # pragma: no cover - 폴백 경로
    SOURCE = "_typo_fallback.py"
    if os.path.dirname(os.path.abspath(__file__)) not in os.sys.path:
        os.sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _typo_fallback import (DIM, F2, FONT_DIR, FONTS, HOT, ORANGE, WHITE,  # noqa: F401
                               _draw_str, draw_pill, draw_round_rect, draw_text,
                               font, measure)
