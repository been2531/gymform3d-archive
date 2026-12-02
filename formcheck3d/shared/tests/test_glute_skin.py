"""glute_skin 규칙 테스트 — Blender 없이 도는 부분만.

v3 의 약속:
  · 구면 반경 격자는 (az, el) 도 단위로 정의되고, 빈 칸은 채운 뒤 스무딩한다
  · 가우시안 커널은 합 1, σ>0
  · 쌍선형 보간은 격자 값을 그대로 재현한다
  · 용접 파라미터는 '정점만 조금' — 스냅 ≤ 2 mm, 용접 ≤ 0.6 mm, 투영 ≤ 5 mm
"""
import numpy as np
import pytest

import glute_skin as GK


def test_gauss_kernel_sums_to_one():
    for s in (0.5, 1.2, 3.0):
        k = GK.gauss_kernel1d(s)
        assert abs(float(k.sum()) - 1.0) < 1e-9
        assert np.all(k > 0)
        assert len(k) % 2 == 1
    with pytest.raises(ValueError):
        GK.gauss_kernel1d(0.0)


def test_fill_grid_fills_hole():
    g = np.zeros((11, 11))
    g[5, 5] = 3.0
    g[5, 6] = 4.0
    out = GK.fill_grid(g, g > 0)
    assert np.isfinite(out).all()
    assert float(out[0, 0]) > 0          # 가장자리까지 채워진다
    assert float(out[5, 5]) == pytest.approx(3.0)


def test_smooth_grid_keeps_constant_and_valid_mask():
    g = np.full((9, 9), 2.5)
    out = GK.smooth_grid(g, 1.0)
    assert np.allclose(out, 2.5, atol=1e-9)
    g2 = np.zeros((9, 9)); g2[4, 4] = 1.0
    valid = g2 > 0
    out2 = GK.smooth_grid(g2, 1.0, valid=valid)
    assert float(out2[4, 4]) == pytest.approx(1.0)      # 유효 칸은 원값 유지


def test_bilinear_reproduces_grid_values():
    g = np.arange(360 * 180, dtype=float).reshape(360, 180) / 1000.0
    # 격자 중심 좌표: az = -180 + (i+0.5)*1, el = -90 + (j+0.5)*1
    for i, j in ((0, 0), (37, 91), (200, 40), (359, 179)):
        az = -180.0 + (i + 0.5)
        el = -90.0 + (j + 0.5)
        assert GK.bilinear(g, az, el, 1.0) == pytest.approx(g[i, j], abs=1e-6)


def test_radius_grid_averages_bins():
    az = np.array([0.2, 0.4, 90.1])
    el = np.array([5.2, 5.4, 5.1])
    r = np.array([10.0, 12.0, 20.0])
    g, valid = GK.radius_grid(az, el, r, bin_deg=1.0, sigma_deg=0.0)
    assert int(valid.sum()) >= 2
    # 같은 칸의 두 점은 평균 11 로 들어간다
    assert float(g[int((0.3 + 180) // 1), int((5.3 + 90) // 1)]) == pytest.approx(11.0, abs=1e-6)


def test_weld_and_projection_limits_are_small():
    p = GK.PARAMS
    assert p["clamp_cm"] <= 0.5            # 투영은 5 mm 이내
    assert p["snap_mm"] <= 2.0
    assert p["weld_mm"] <= 0.6
    assert p["bin_deg"] <= 2.0 and p["sigma_deg"] > 0
    assert GK.W_MIN > 0
