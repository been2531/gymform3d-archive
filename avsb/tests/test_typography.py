"""타이포 — tierlist/typo.py 와 같은 문법을 쓰는지(폰트·수치·색)."""
import hashlib
import os

import skia

import avsb_lib as L
import typo

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED = os.path.normpath(os.path.join(HERE, "..", "tierlist", "typo.py"))


def test_fonts_exist():
    for key in ("display", "black", "bold", "semi", "medium"):
        assert os.path.exists(typo.FONTS[key]), f"missing font {key}: {typo.FONTS[key]}"


def test_brand_colours():
    assert typo.WHITE == (245, 245, 246)
    assert typo.ORANGE == (255, 106, 26)
    assert typo.HOT == (255, 168, 96)
    assert L.SAFE_UI == (64, 250, 940, 1648)
    assert L.SAFE_34 == (0, 240, 1080, 1680)


def test_measures_are_stable():
    """같은 문자열이 같은 폭으로 측정돼야 렌더·QC 가 같은 값을 본다."""
    w1 = typo.measure("black", 34, "ANSWER B", 0.6)
    w2 = typo.measure("black", 34, "ANSWER B", 0.6)
    assert abs(w1 - w2) < 1e-9
    assert w1 > 100


def test_ink_box_is_tight():
    x0, y0, x1, y1 = L.ink_box("WHICH REP", "display", 96, -1.0)
    assert x1 - x0 > 400 and y1 - y0 > 40
    assert y0 < 0 < y1          # 베이스라인 위아래로 잉크가 걸친다


def test_matches_shared_tierlist_typo_when_present():
    """tierlist/typo.py 가 저장소에 있으면 같은 폰트·같은 측정값이어야 한다(이중 구현 금지)."""
    if not os.path.exists(SHARED):
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("_tierlist_typo_test", SHARED)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert (m.WHITE, m.ORANGE, m.HOT) == (typo.WHITE, typo.ORANGE, typo.HOT)
    for key in ("display", "black", "bold", "semi"):
        assert os.path.basename(m.FONTS[key]) == os.path.basename(typo.FONTS[key])
    for text, size in (("ANSWER B", 34), ("WHICH REP", 96)):
        assert abs(m.measure("black", size, text) - typo.measure("black", size, text)) < 0.5
