"""둔근 보정 규칙 테스트 — glute_deform (bpy 없이 검사 가능한 부분).

    python3 -m pytest work/avsb/shared/tests -q

03번 v2 반려 사유("엉덩이 근육이 저리 크나?")의 원인(고관절 굴곡 시 스키닝 표면 신장)과
보정 방식(굴곡 연동 셰이프키)이 코드로 되돌아오지 않게 고정한다.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import glute_deform as GD  # noqa: E402


def test_defaults_are_calibrated_values():
    assert GD.DEFAULTS["fade_below_cm"] > GD.DEFAULTS["fade_above_cm"]   # 아래(볼기주름)로 더 넓게
    assert 0.0 < GD.DEFAULTS["factor"] <= 1.0
    assert 1 <= GD.DEFAULTS["iterations"] <= 12


def test_param_validation():
    with pytest.raises(RuntimeError):
        GD.apply(object(), object(), factor=0.0)
    with pytest.raises(RuntimeError):
        GD.apply(object(), object(), iterations=0)


def test_apply_rejects_non_object():
    with pytest.raises(RuntimeError):
        GD.apply("mesh-data-without-object", object())


def test_driver_expression_clamps_between_rest_and_full():
    start, span = 0.757, 0.415
    def val(q):
        return max(0.0, min(1.0, (start - q) / span))
    assert val(1.0) == 0.0                      # 선 자세(굴곡 0°) → 보정 0 (항등)
    assert 0.0 < val(0.676) < 1.0               # 95° → 부분
    assert val(0.342) == pytest.approx(1.0)     # 140° → 최대
    assert val(0.0) == 1.0                      # 클램프


def test_group_names_are_stable():
    assert GD.GLUTE_GROUP == "GLUTES"           # build_shared_rig2 가 만든 마스크
    assert GD.CORRECT_KEY == "glute_correct"
    assert GD.MOD_NAME != GD.CORRECT_KEY        # 모디파이어와 셰이프키를 섞지 않는다
