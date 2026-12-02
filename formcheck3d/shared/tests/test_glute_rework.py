"""glute_rework 규칙 테스트 — bpy 없이 도는 수치 규칙만 검사한다.

Blender 없이 import 되므로 '모듈이 bpy 를 요구하지 않는다'도 함께 검증된다.
"""
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(_ROOT, "shared"))
import glute_rework as G  # noqa: E402


def test_envelope_is_monotone_and_targets_are_lower():
    zs = [p[0] for p in G.ENVELOPE]
    ys = [p[1] for p in G.ENVELOPE]
    assert zs == sorted(zs)
    apex = max(range(len(ys)), key=lambda i: ys[i])
    assert 88.0 <= zs[apex] <= 96.0, "둔근 정점은 z 88~96 cm 사이여야 한다"
    assert ys[apex] <= 13.0, "목표 정점은 13 cm 이하(현행 15.0)"
    # 허리(106 cm)는 거의 건드리지 않는다
    assert G._env(106.0) >= 8.4
    # 정점에서 최소 1.5 cm 는 깎는다
    assert G.CUR_PUBLISHED[92] - G._env(92.0) >= 1.5


def test_envelope_profile_has_single_bump():
    """둔근 외피는 위·아래로 줄어드는 단일 볼록 곡선이어야 한다(단차 금지)."""
    z = np.arange(80, 109, 0.5)
    y = G._env(z)
    d = np.diff(y)
    up = d > 1e-9
    # 증가 구간은 앞쪽 한 덩어리로만
    changes = np.count_nonzero(np.diff(up.astype(int)) == 1)
    assert changes <= 1, f"외피가 여러 번 꺾인다(changes={changes})"
    assert np.all(np.diff(y) < 0.6), "구간 기울기가 너무 급하다"


@pytest.mark.parametrize("name", sorted(G.PROFILES))
def test_profiles_are_valid_weights(name):
    prof = G.PROFILES[name]
    zs = [p[0] for p in prof]
    us = [p[1] for p in prof]
    assert zs == sorted(zs)
    assert all(0.0 <= u <= 1.0 for u in us)
    assert all(b <= a + 1e-9 for a, b in zip(us, us[1:])), "z 가 커질수록 대퇴 웨이트는 줄어야 한다"
    assert us[0] >= 0.9, "볼기주름 아래는 대퇴를 따라야 한다"
    assert us[-1] <= 0.02, "허리 높이에서는 골반 고정"


def test_anchor_is_stiffer_than_follow():
    def at(name, z):
        p = G.PROFILES[name]
        return float(np.interp(z, [q[0] for q in p], [q[1] for q in p]))
    assert at("anchor", 90.0) < at("follow", 90.0)
    assert at("anchor", 87.0) <= 0.3, "anchor 는 볼기주름 위를 골반에 붙인다"


def test_default_sculpt_params_are_sane():
    s = G.DEFAULT_SCULPT
    assert s["alpha"] > 0
    assert s["z_lo"] < s["z_hi"]
    assert s["z_fade"] > 0
    assert s["y_start"] < s["y_full"]
    assert s["lat_in"] < s["lat_out"]
    assert 0.0 <= s["side_press"] <= 2.0
    assert 0.0 <= s["crease"] <= 2.0


def test_smooth_and_softpos_edges():
    assert G._smooth(np.array([0.0]), 0.0, 10.0)[0] == pytest.approx(0.0)
    assert G._smooth(np.array([10.0]), 0.0, 10.0)[0] == pytest.approx(1.0)
    mid = G._smooth(np.array([5.0]), 0.0, 10.0)[0]
    assert 0.4 < mid < 0.6
    # 부드러운 양수부: 큰 값에서는 x 에 수렴, 0 근처에서는 0
    assert G._softpos(np.array([10.0]), 0.55)[0] == pytest.approx(10.0, abs=0.3)
    assert G._softpos(np.array([0.0]), 0.55)[0] == pytest.approx(0.0, abs=0.01)
    assert np.all(np.diff(G._softpos(np.linspace(-3, 3, 20), 0.55)) > 0)
