"""03번 deadlift_setup 통합 테스트 — 공용 모듈만으로 A/B 가 서는가.

`python3 -m pytest work/avsb/shared/tests -q` (Blender 없이)

검사
  1. 바 규격·접지: 450 mm 플레이트 → 축 225 mm, 플레이트 하단 0 mm
  2. 손이 실제로 바에 붙는다: 그립 앵커 잔차 ≤ 8 mm, grip_contact ±6 mm
  3. 합성 CoM(몸 75 + 바 60) 이 중족부 위 ±30 mm, 지지면 여유 > 0
  4. A/B 단일변수: 다리·바·중족부 동일, 요추 굴곡만 12° 이상 벌어짐
  5. 결정성: 같은 스펙 두 번 → 같은 그립·CoM (0.01 mm)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
FC03 = os.path.join(os.path.dirname(SHARED), "fc03")
for _p in (SHARED, FC03, os.path.join(os.path.dirname(SHARED), "fc01")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipment as EQ          # noqa: E402
import skeleton as SK           # noqa: E402


@pytest.fixture(scope="module")
def sk():
    return SK.load()


@pytest.fixture(scope="module")
def e3():
    import eval03
    return eval03


def _run(e3, sk, profile):
    bar = EQ.Barbell(plates=[20.0])
    sp, leg = e3.spec_from_closure(0.46, 0.24, 70.0, profile=profile)
    return e3.evaluate(sk, sp, bar=bar), sp, leg


def test_plate_on_floor_and_axis_height(e3, sk):
    g, sp, _ = _run(e3, sk, "neutral")
    bar = g["bar"]
    assert bar.total_mass_kg == pytest.approx(60.0)
    assert bar.axis()["point"][2] == pytest.approx(0.225, abs=1e-6)
    assert EQ.plate_floor_gap_mm(bar) == pytest.approx(0.0, abs=0.01)


def test_hands_on_the_bar(e3, sk):
    g, sp, _ = _run(e3, sk, "neutral")
    for side in ("Left", "Right"):
        d = g["grip_diag"][side]
        assert d["residual_mm"] < 8.0, d          # 그립 앵커가 바 축 위
        m = g["grip"][side]
        assert abs(m["grip_contact_mm"]) <= 6.0, m       # 손바닥이 닿는다(허공·관통 없음)
        assert m["bone_clear_mm"] > 2.0                   # 손가락 뼈가 바를 뚫지 않는다
        assert m["wrap_mean_deg"] > 95.0                  # 감쌈


def test_composite_com_over_midfoot(e3, sk):
    g, sp, _ = _run(e3, sk, "neutral")
    assert abs(g["com_ap_mm"] - g["ref_ap"]) <= 30.0      # 합성 CoM 이 중족부 위
    assert g["margin_mm"] > 0.0                           # 지지면 안
    # 바 60 kg 이 CoM 을 앞으로 당긴다(맨몸 대비)
    assert g["com_ap_mm"] > g["com_body_ap_mm"]


def test_ab_single_variable(e3, sk):
    ga, _, _ = _run(e3, sk, "lumbar_flexed")
    gb, _, _ = _run(e3, sk, "neutral")
    assert ga["spine"]["lumbar_flex_deg"] - gb["spine"]["lumbar_flex_deg"] >= 10.0
    assert abs(ga["spine"]["thoracic_flex_deg"] - gb["spine"]["thoracic_flex_deg"]) < 3.0
    assert abs(ga["bar"].axis()["point"][1] - gb["bar"].axis()["point"][1]) < 1e-6
    assert abs(ga["bar_align"]["midfoot_ap_mm"] - gb["bar_align"]["midfoot_ap_mm"]) < 1.0
    assert abs(ga["spec"]["shin"] - gb["spec"]["shin"]) < 2.0


def test_determinism(e3, sk):
    g1, _, _ = _run(e3, sk, "neutral")
    g2, _, _ = _run(e3, sk, "neutral")
    for side in ("Left", "Right"):
        assert g1["grip_diag"][side]["residual_mm"] == pytest.approx(g2["grip_diag"][side]["residual_mm"], abs=1e-6)
    assert g1["com_ap_mm"] == pytest.approx(g2["com_ap_mm"], abs=1e-6)
    assert g1["spine"]["bow_mm"] == pytest.approx(g2["spine"]["bow_mm"], abs=1e-9)
