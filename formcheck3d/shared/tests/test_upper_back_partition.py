"""등 분할 규칙(shared/upper_back_partition.py)의 배타성 검증.

LATS·TRAPS_MID_LOW·RHOMBOIDS·ROTATOR_CUFF 를 **같이 점등**했을 때 겹침 띠가 생기지 않으려면
같은 정점이 두 그룹에 속하면 안 된다. 눈으로만 확인하면 마스크를 손볼 때마다 다시 생기므로
정점 격자로 기계 검사한다.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import upper_back_partition as UBP  # noqa: E402


def _grid():
    """몸통 뒤면을 덮는 격자 — |x| 0~0.20, z 1.05~1.42, y 0.00~0.16."""
    xs = np.arange(0.0, 0.201, 0.004)
    zs = np.arange(1.050, 1.421, 0.004)
    ys = np.array([0.02, 0.06, 0.10, 0.14])
    g = np.array([(x, y, z) for v in ys for y in [v] for z in zs for x in xs])
    return g


def _run(P, arm=0.0, cap_far=True):
    n = len(P)
    N = np.tile([0.0, 1.0, 0.0], (n, 1))                 # 전부 뒤를 향한 면
    arm_w = np.full(n, arm)
    rel = np.tile([0.0, 0.0, -1.0 if cap_far else 0.0], (n, 1))  # 캡 밖(멀리) / 안
    if not cap_far:
        rel = np.zeros((n, 3))
    return UBP.partition(P, N, arm_w, rel)


def test_no_vertex_belongs_to_two_back_muscles():
    P = _grid()
    m = _run(P)
    stack = np.stack([m[g] for g in UBP.BACK_GROUPS]).astype(int)
    assert stack.sum(0).max() <= 1, "같은 정점을 두 근육이 덮는다(겹침 띠)"


def test_whole_back_is_covered_once():
    """등 면 안쪽(삼각근 캡·위팔 제외)은 빈틈 없이 한 그룹에 속한다.

    정중선(x 0.012~0.026)은 요추 기립근 자리라 일부러 비긴다 — 검사 범위를 x > 0.03 으로 둔다.
    """
    P = _grid()
    m = _run(P)
    x, z = P[:, 0], P[:, 2]
    inner = (P[:, 1] > 0.03) & (x > 0.03) & (x < 0.185) & (z > 1.08) & (z < 1.395)
    covered = np.stack([m[g] for g in UBP.BACK_GROUPS]).any(0)
    holes = inner & ~covered
    assert holes.sum() == 0, "등 안쪽에 빈 구멍: %d (예: %s)" % (
        int(holes.sum()), np.round(P[holes][:3], 3).tolist())


def test_scapular_band_splits_medial_to_lateral():
    """견갑대(z 1.30~1.39)는 안쪽부터 능형 → 승모 → 회전근개 순서다."""
    P = np.array([[0.02, 0.10, 1.34], [0.08, 0.10, 1.34], [0.13, 0.10, 1.34]])
    m = _run(P)
    assert m["RHOMBOIDS"][0] and not m["TRAPS_MID_LOW"][0] and not m["ROTATOR_CUFF"][0]
    assert m["TRAPS_MID_LOW"][1] and not m["RHOMBOIDS"][1] and not m["ROTATOR_CUFF"][1]
    assert m["ROTATOR_CUFF"][2] and not m["TRAPS_MID_LOW"][2] and not m["RHOMBOIDS"][2]


def test_lats_own_the_lumbar_back_laterally():
    P = np.array([[0.10, 0.10, 1.12], [0.02, 0.10, 1.10]])
    m = _run(P)
    assert m["LATS"][0], "요추 가쪽은 광배다"
    assert not m["TRAPS_MID_LOW"][0]
    assert not m["LATS"][1] and not m["TRAPS_MID_LOW"][1], "정중선(기립근 자리)은 비어 있어야 한다"


def test_deltoid_cap_and_humerus_are_not_back_muscle():
    P = np.array([[0.14, 0.12, 1.36]])
    assert not any(m[0] for m in _run(P, arm=0.9).values()), "위팔이 덮는 면은 제외"
    assert not any(m[0] for m in _run(P, cap_far=False).values()), "삼각근 캡 안쪽은 제외"
