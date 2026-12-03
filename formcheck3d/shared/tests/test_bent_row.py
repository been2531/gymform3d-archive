"""07번 벤트오버 로우 회귀 테스트 — 솔버·QC·A/B 판정이 뒤집히지 않게.

`solve_07.build()` 를 그대로 돌린다(수십 초). 값이 아니라 **판정**을 고정한다:
  · B 하단·상단 = 전 항목 PASS
  · A 하단 = B 와 같은 자세라 PASS
  · A 상단 = 몸통 각 캘리브레이션 **하나만** FAIL(의도한 반동)
  · 바-어깨 거리: A 는 0, B 는 300 mm 안팎 줄어든다(실제로 당긴다)
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
FC07 = os.path.join(os.path.dirname(SHARED), "fc07")
for p in (SHARED, FC07):
    if p not in sys.path:
        sys.path.insert(0, p)

import qc as QC          # noqa: E402

solve_07 = pytest.importorskip("solve_07")


@pytest.fixture(scope="module")
def built():
    specs, qcs, phases = solve_07.build()
    return specs, qcs, phases


def test_bottom_variants_share_the_pose(built):
    specs, qcs, _ = built
    a, b = specs["07A_bottom"], specs["07B_bottom"]
    for k in ("hip", "shin", "torso", "arm_flex", "elbow", "bar_y_m", "bar_z_m"):
        assert a[k] == pytest.approx(b[k])


def test_locked_hinge_passes_every_check(built):
    _specs, qcs, _ = built
    for tag in ("07B_bottom", "07B_top"):
        assert qcs[tag]["verdict"] == QC.PASS, (tag, qcs[tag]["fails"], qcs[tag]["warnings"])


def test_torso_swing_fails_only_the_torso(built):
    _specs, qcs, _ = built
    assert qcs["07A_bottom"]["verdict"] == QC.PASS
    assert qcs["07A_top"]["verdict"] == QC.FAIL
    assert qcs["07A_top"]["fails"] == ["torso_incline 캘리브레이션"]


def test_swing_vs_pull_is_the_discriminator(built):
    _specs, _qcs, ph = built
    assert ph["A"]["shoulder_bar_change_mm"] == pytest.approx(0.0, abs=2.0)   # 팔이 그대로
    assert ph["B"]["shoulder_bar_change_mm"] < -250.0                         # 팔이 당긴다
    assert ph["B"]["bar_rise_mm"] > ph["A"]["bar_rise_mm"] * 3.0
    assert abs(ph["A"]["swing_deg"]) >= 12.0 and abs(ph["B"]["swing_deg"]) <= 1.0


def test_bar_is_held_above_the_floor(built):
    specs, qcs, _ = built
    for tag in ("07B_bottom", "07A_bottom", "07B_top", "07A_top"):
        assert specs[tag]["bar_z_m"] > 0.5
        assert specs[tag]["bar_mode"] == "hold"
