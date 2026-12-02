"""pad_contact 규칙 테스트 — 평면 접촉(연부 압축)은 **눌린 면만** 만들고 나머지는 건드리지 않는다.

    python3 -m pytest work/avsb/shared/tests -q

검사
  ① 접촉면은 평평해지고 관통하지 않는다(최소 높이 = settle)
  ② band 밖(떠 있는 살)은 0 mm — 04A 의 들린 엉덩이를 건드리지 않는다
  ③ 접촉면 밖(경계 완충)은 0 과 접촉면 변위 사이에서 단조
  ④ 메시 그래프 평탄화가 변위장을 매끈하게 하고, 다시 맞춘 뒤에도 접지 오차가 유지된다
  ⑤ 퍼짐(spread)은 눌린 부피를 접촉 중심 바깥으로 민다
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

import pad_contact as PC  # noqa: E402

PAD = 0.45


def _blob(gap_mm=20.0, n=21, span_mm=120.0, z=0.47):
    """바닥에서 gap_mm 만큼 뜬 둥근 살덩이 — 가운데가 가장 낮다."""
    g = np.linspace(-span_mm / 2, span_mm / 2, n) / 1000.0
    X, Y = np.meshgrid(g, g)
    r = np.hypot(X, Y)
    zz = z + 0.020 * (r / (span_mm / 2000.0)) ** 2
    co = np.stack([X, Y, zz], -1).reshape(-1, 3)
    co[:, 2] = np.maximum(co[:, 2], PAD + gap_mm / 1000.0)
    return co, np.ones(len(co), bool)


def test_flatten_reaches_settle_without_penetration():
    co, mask = _blob(gap_mm=20.0)
    out, rep = PC.displace(co, mask, PAD, band_mm=50.0, patch_mm=22.0, settle_mm=1.0,
                           spread=0.0)
    h0 = PC.heights_mm(co[:, 2], PAD)
    h1 = PC.heights_mm(out[:, 2], PAD)
    assert rep["gap_before_mm"] == pytest.approx(h0.min(), abs=0.05)
    assert h1.min() == pytest.approx(1.0, abs=0.05)          # 접지 오차 = settle
    assert h1.min() > 0.0                                     # 관통 없음
    # 접촉면(가장 낮은 22 mm 이내)은 평평해진다 — 높이 폭이 0 에 가깝다
    face = h0 <= h0.min() + 22.0
    assert face.sum() > 50
    assert (h1[face].max() - h1[face].min()) < 0.6


def test_band_isolation_leaves_lifted_flesh_alone():
    co, mask = _blob(gap_mm=75.0)          # 04A 들린 엉덩이와 같은 높이
    out, rep = PC.displace(co, mask, PAD, band_mm=47.0)
    assert rep["n_moved"] == 0
    assert rep["gap_after_mm"] == pytest.approx(rep["gap_before_mm"], abs=1e-6)
    assert np.allclose(out, co)


def test_flatten_preserves_height_order_and_ends_at_band():
    """눌린 뒤에도 높이 순서는 유지되고(표면이 뒤집히지 않는다), band 밖은 변위 0."""
    co, mask = _blob(gap_mm=20.0)
    h0 = PC.heights_mm(co[:, 2], PAD)
    d = PC.depths(h0, h0.min(), band_mm=60.0, patch_mm=22.0, settle_mm=1.0)
    order = np.argsort(h0, kind="stable")
    h1 = h0 - d
    assert np.all(np.diff(h1[order]) >= -1e-6)        # 순서 보존
    assert d[order][-1] == pytest.approx(0.0, abs=1e-9)


def test_graph_smoothing_keeps_contact_and_removes_spikes():
    """격자 메시에 톱니 모양 높이를 주고 평탄화 — 최대 변위는 유지, 이웃 간 변위차는 줄어든다."""
    n = 21
    g = np.linspace(-60, 60, n) / 1000.0
    X, Y = np.meshgrid(g, g)
    rnd = ((np.arange(n * n) % 7) * 0.004).reshape(n, n)
    co = np.stack([X, Y, 0.47 + np.abs(X) * 0 + Y * 0 + 0.02 + rnd], -1).reshape(-1, 3)
    mask = np.ones(len(co), bool)
    edges = []
    for i in range(n):
        for j in range(n):
            k = i * n + j
            if j + 1 < n:
                edges.append((k, k + 1))
            if i + 1 < n:
                edges.append((k, k + n))
    edges = np.array(edges)
    h0 = PC.heights_mm(co[:, 2], PAD)
    d0 = PC.depths(h0, h0.min(), band_mm=60.0, patch_mm=20.0, settle_mm=1.0)
    d1 = PC.smooth_on_graph(d0, edges, mask, iters=6, rescale_to=max(h0.min() - 1.0, 0.0))
    rib0 = np.abs(d0[edges[:, 0]] - d0[edges[:, 1]]).mean()
    rib1 = np.abs(d1[edges[:, 0]] - d1[edges[:, 1]]).mean()
    assert rib1 < rib0 * 0.75

    out, rep = PC.displace(co, mask, PAD, band_mm=60.0, patch_mm=20.0, settle_mm=1.0,
                           spread=0.0, edges=edges, smooth_iters=6)
    assert rep["gap_after_mm"] <= 2.0


def test_spread_pushes_flesh_outward():
    co, mask = _blob(gap_mm=20.0)
    c = co[:, :2].mean(0)
    out0, _ = PC.displace(co, mask, PAD, band_mm=50.0, patch_mm=22.0, spread=0.0)
    out1, _ = PC.displace(co, mask, PAD, band_mm=50.0, patch_mm=22.0, spread=0.35)
    r0 = np.linalg.norm(out0[:, :2] - c, axis=1)
    r1 = np.linalg.norm(out1[:, :2] - c, axis=1)
    assert (r1 >= r0 - 1e-9).all()
    assert (r1 - r0).max() > 1e-4        # 밀려 퍼진 정점이 있다
