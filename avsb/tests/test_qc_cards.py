"""QC 카드 실측 — A/B가 정말 다른 그림인지, 잉크가 있는지(합성 이미지로 게이트 자체를 검증).

2026-11-28 실제 버그 회귀 방지: 크롭 크기 계산에서 루프 변수를 잘못 참조해
`min(...)` 이 3px 을 돌려주면서 **모든 카드가 '동일'로 통과**했던 적이 있다.
"""
import json
import os
import tempfile

import numpy as np
import PIL.Image

import duel_qc

CARDS = {"A": {"x": 64, "y": 636, "w": 424, "h": 570},
         "B": {"x": 516, "y": 636, "w": 424, "h": 570}}


def make_still(dirpath, draw_a, draw_b):
    im = np.full((1920, 1080, 3), 11, np.uint8)
    for slot, fn in (("A", draw_a), ("B", draw_b)):
        c = CARDS[slot]
        im[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] = (243, 236, 223)
        fn(im, c)
    p = os.path.join(dirpath, "still.png")
    PIL.Image.fromarray(im).save(p)
    return p


def ink_shape(offset=0):
    def draw(im, c):
        y, x = c["y"] + 200, c["x"] + 120 + offset
        im[y:y + 220, x:x + 160] = (24, 24, 26)
    return draw


def layout_with(still):
    return dict(cards=CARDS, stills={"question": still})


def test_different_cards_pass():
    with tempfile.TemporaryDirectory() as td:
        still = make_still(td, ink_shape(0), ink_shape(60))
        assert duel_qc.check_cards(layout_with(still)) == []


def test_identical_cards_are_caught():
    with tempfile.TemporaryDirectory() as td:
        still = make_still(td, ink_shape(0), ink_shape(0))
        fails = duel_qc.check_cards(layout_with(still))
        assert any("identical" in f for f in fails), fails


def test_empty_cards_are_caught():
    with tempfile.TemporaryDirectory() as td:
        still = make_still(td, lambda im, c: None, ink_shape(40))
        fails = duel_qc.check_cards(layout_with(still))
        assert any("pose ink only" in f for f in fails), fails


def test_missing_still_is_skipped():
    assert duel_qc.check_cards(dict(cards=CARDS, stills={})) == []
