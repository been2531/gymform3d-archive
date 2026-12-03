"""공용 복장(mannequin_gear) 회귀 테스트 — Blender 없이 도는 순수 로직만 검사한다.

    python3 -m pytest work/avsb/shared/tests -q

지키려는 계약
  ① 비니는 '수영모'가 아니라 골지 48 · 6패널 다트 크라운이다(제원 고정)
  ② 크라운은 두상 꼭대기보다 1~1.8cm 위에서 닫히고, 뒤통수 쪽으로 흐른다
  ③ hl 투과는 몸(정점/코너 어느 도메인이든) → 쇼츠(코너) 로 정확히 옮겨진다
  ④ 경계가 면 단위로 톱니처럼 끊기지 않도록 색을 부드럽게 만든다
"""
from __future__ import annotations

import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
TOOLS = os.path.join(os.path.dirname(SHARED), "tools")
for p in (SHARED, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

import mannequin_gear as MG  # noqa: E402
import gear_qc_lib as GQ     # noqa: E402


# ---------------------------------------------------------------- 비니 제원
def test_beanie_has_48_ribs_and_6_panels():
    assert 36 <= MG.BEANIE_RIBS <= 48
    assert MG.BEANIE_RIBS == 48
    assert MG.BEANIE_PANELS == 6
    assert MG.BEANIE_SEGMENTS == MG.BEANIE_RIBS * MG.BEANIE_SEG_PER_RIB


def test_beanie_rings_rise_monotonically():
    rings = MG.beanie_rings()
    zs = [r[0] for r in rings]
    assert zs == sorted(zs), "제어점 z 가 단조 증가해야 한다"
    assert rings[0][0] <= 168.6, "밑단은 귀 위(168cm 부근)"
    assert MG.BEANIE_APEX_Z > zs[-1]


def test_beanie_crown_slack_above_skull():
    """두상 꼭대기 177.4cm 기준 — 크라운은 1~1.8cm 위(정수리 여유)에서 닫힌다."""
    assert 178.5 <= MG.BEANIE_APEX_Z - 177.4 + 177.4 <= 179.4
    assert 1.0 <= MG.BEANIE_APEX_Z - 177.4 <= 1.9


def test_beanie_crown_drifts_backwards():
    """크라운 중심이 뒤(+y)로 흘러야 '힙한' 실루엣이 된다."""
    rings = MG.beanie_rings()
    cuff_cy = rings[2][3]
    crown_cy = rings[-1][3]
    assert crown_cy - cuff_cy >= 0.8


def test_cuff_is_widest_at_fold():
    rings = MG.beanie_rings()
    rx = [r[1] for r in rings[:11]]
    assert max(rx) == pytest.approx(rx[8], abs=1e-6), "접힘선(9번째 링)이 단의 최대 폭"
    assert rx[8] > rings[11][1], "크라운은 접힘선보다 안쪽에서 시작한다(접힌 단 그림자)"


def test_rib_offset_is_small_but_present():
    """골지는 '골판지'가 아니라 1mm 급 요철이어야 한다."""
    amp = 0.055
    vals = [MG.beanie_radial_offset(t, 170.0, amp) for t in range(0, 360, 1)]
    assert max(vals) > 0.03 and min(vals) < -0.03
    assert max(abs(v) for v in vals) < 0.25


def test_panel_groove_is_inward_on_crown():
    """6패널 이음선(30°+60k)은 크라운에서 안쪽 홈이어야 한다."""
    seam = MG.BEANIE_PANEL_OFFSET_DEG
    at_seam = MG.beanie_radial_offset(seam, 176.0, 0.02)
    mid_panel = MG.beanie_radial_offset(seam + 30.0, 176.0, 0.02)
    assert at_seam < mid_panel - 0.1


def test_beanie_surface_ribs_off_is_smooth():
    rings = MG.beanie_rings()
    a = MG.beanie_surface_xyz(12.0, 170.0, rings, ribs=False)
    b = MG.beanie_surface_xyz(13.0, 170.0, rings, ribs=False)
    r = MG.beanie_surface_xyz(12.0, 170.0, rings, ribs=True)
    assert a != b                                   # 옆으로 이동
    assert math.dist(a, r) > 0.0                    # 골지 변위가 살아 있다
    assert math.dist(a, r) < 0.3


# ---------------------------------------------------------------- hl 도메인 변환
def test_point_colors_from_corner_colors_averages():
    corners = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)]
    loops = [0, 0, 1]
    out = MG.point_colors_from_corner_colors(corners, loops, 2)
    assert out[0][:3] == pytest.approx((0.5, 0.5, 0.0))
    assert out[1][:3] == pytest.approx((0.0, 0.0, 0.0))


def test_loop_colors_from_point_colors_is_exact():
    pts = [(0.0, 1.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0)]
    out = MG.loop_colors_from_point_colors(pts, [1, 0, 1])
    assert out == [pts[1], pts[0], pts[1]]


def test_hl_from_weights_channels():
    w = {"GLUTES": 0.9, "CORE": 0.1, "Hips": 1.0}
    c = MG.hl_from_weights(w, {"r": ["CORE"], "g": ["GLUTES"], "b": ["JOINTS"]})
    assert c == (0.0, 1.0, 0.0, 1.0)
    c2 = MG.hl_from_weights({"CORE": 0.8}, {"r": ["CORE"], "g": [], "b": []})
    assert c2[0] == 1.0


def test_smooth_vertex_colors_softens_step():
    # 정점 0..3, 0/1 초록 · 2/3 검정
    cols = [(0, 1, 0, 1)] * 2 + [(0, 0, 0, 1)] * 2
    edges = [(0, 1), (1, 2), (2, 3)]
    out = MG.smooth_vertex_colors(cols, edges, 4, iters=2, self_w=0.5)
    assert out[1][1] < 1.0 and out[2][1] > 0.0
    assert all(0.0 <= c[1] <= 1.0 for c in out)


def test_smooth_leaves_single_vertex_alone():
    out = MG.smooth_vertex_colors([(0.3, 0.3, 0.3, 1)], [], 1, iters=3)
    assert out[0][:3] == pytest.approx((0.3, 0.3, 0.3))


# ---------------------------------------------------------------- 복장 제원
def test_gear_objects_contract():
    assert "pro_shorts" in MG.GEAR_OBJECTS
    assert "pro_beanie" in MG.GEAR_OBJECTS
    assert "faceless_head" in MG.GEAR_OBJECTS


def test_shorts_preset_covers_pelvis_to_midthigh():
    cfg = MG.PRESET
    assert 100.0 <= cfg["waist_z"] <= 108.0
    assert 68.0 <= cfg["thigh_z"] <= 74.0
    assert cfg["waist_z"] > cfg["thigh_z"]
    assert 2.0 <= cfg["band_h"] <= 4.0


def test_beanie_material_is_matte_charcoal():
    s = MG.BEANIE_SPEC
    assert max(s["base"]) < 0.05            # 차콜
    assert s["roughness"] >= 0.9            # 매트(플라스틱 광택 금지)
    assert s["specular"] <= 0.1
    assert 0.5 <= s["sheen"] <= 0.7         # 니트 섬유감


# ---------------------------------------------------------------- 쇼츠 밀착 스택(def)
def test_shorts_fit_defaults_kill_back_poke_through():
    """2026-12-03 07 후면 흰 얼룩 수정의 회귀 방지.

    · dqs      : 천 스킨을 몸과 같은 DQS 로(둔근 부피가 천을 뚫던 원인)
    · use_shrink False : Shrinkwrap 전정점 스냅은 허리통·다리통을 같은 표면에
                          겹쳐 천이 자체 교차한다. 기하 고정(finalize_gear)이 정본.
    · sub >= 1 : 근육 리본(2~4 mm 돌기)을 천 해상도로 넘지 않게
    · fit_offset >= 0.25 cm : 맨살 위 최소 간격
    """
    f = MG.SHORTS_FIT
    assert f["dqs"] is True
    assert f["use_shrink"] is False
    assert int(f["sub"]) >= 1
    assert 0.25 <= float(f["fit_offset"]) <= 0.6
    assert int(f["polish_i"]) >= 3          # 뼈대 변형의 주름·접힘 제거


def test_shorts_glow_stays_calibrated():
    g = MG.SHORTS_GLOW
    assert g["dye"] <= 0.2 and g["emit"] <= 0.25     # 천이 형광등이 되지 않게


# ---------------------------------------------------------------- QC 요약
def test_qc_summarize_counts_pen_and_gap():
    ds = [-0.4, -0.02, 0.3, 0.5, 1.5]
    r = GQ.summarize(ds)
    assert r["pen"] == 1 and r["gap"] == 1
    assert r["min"] == -0.4 and r["max"] == 1.5


def test_qc_summarize_empty():
    assert GQ.summarize([])["n"] == 0
