"""08(바벨 컬)·09(RDL) 회귀 테스트 — 솔버·QC·A/B 판정이 뒤집히지 않게.

`solve_08.build()` · `solve_09.build()` 를 그대로 돌린다(합쳐 1분 안팎). 값이 아니라 **판정**을 고정한다:

  08  · B 하단·상단 전 항목 PASS · A 하단 PASS
      · A 상단은 상완 전방각·팔꿈치 굴곡만 FAIL (의도한 '팔꿈치 드리프트')
      · A 는 팔꿈치가 몸통 앞으로 100 mm 이상 나가고, 바가 B 보다 앞·위에 있다
  09  · A·B 모두 PASS
      · A/B 는 **바 높이·바-넙다리 거리**가 같고 무릎·골반 후방만 다르다
      · 카탈로그(있으면) 08=curl_stand · 09=rdl_hinge 의 수치 범위 안에 있다
  공용  · `barbell_hold.evaluate` == `fc07/eval07.evaluate` (같은 자세에서 수치 동일)
      · `qc.proj_error` 가 음수 각(정강이 뒤로 기움)의 부호를 보존한다
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
AVSB = os.path.dirname(SHARED)
for p in (SHARED, os.path.join(AVSB, "fc01"), os.path.join(AVSB, "fc03"),
          os.path.join(AVSB, "fc07"), os.path.join(AVSB, "fc08"), os.path.join(AVSB, "fc09")):
    if p not in sys.path:
        sys.path.insert(0, p)

import barbell_hold as BH          # noqa: E402
import qc as QC                    # noqa: E402
import skeleton as SK              # noqa: E402

solve_08 = pytest.importorskip("solve_08")
solve_09 = pytest.importorskip("solve_09")

CATALOG = os.path.join(SHARED, "exercise_catalog_db.json")
VGROUPS = os.path.join(SHARED, "char1_vertex_groups.json")


@pytest.fixture(scope="module")
def built08():
    return solve_08.build()


@pytest.fixture(scope="module")
def built09():
    return solve_09.build()


# ---------------------------------------------------------------- 공용 모듈
def test_barbell_hold_matches_eval07():
    """공용 barbell_hold 는 fc07 평가기와 같은 수치를 낸다(회귀 보존)."""
    eval07 = pytest.importorskip("eval07")
    sk = SK.load()
    sp = dict(hip=29.01, shin=6.29, torso=52.0, head=-28.6, arm_flex=2.0, arm_abd=6.0, elbow=4.0,
              wrist=0.0, ankle=0.0, toe=0.0, pelvis=0.0, leg_out=8.0, shin_out=2.0,
              foot_yaw=6.0, fingers="bar_grip", palm=[0.0, 0.62, -0.78], profile="neutral")
    a = BH.evaluate(sk, dict(sp), plates=[10])
    b = eval07.evaluate(sk, dict(sp))
    for k in ("com_ap_mm", "margin_mm", "knee_flexion", "hip_flexion", "torso"):
        assert a[k] == pytest.approx(b[k], abs=1e-6)
    assert a["bar"].axis()["point"] == pytest.approx(b["bar"].axis()["point"], abs=1e-6)
    assert a["grip"]["Left"]["grip_contact_mm"] == pytest.approx(
        b["grip"]["Left"]["grip_contact_mm"], abs=1e-6)


def test_proj_error_keeps_sign_for_backward_shin():
    """정강이가 뒤로 기운 자세(힙 힌지)에서 투영 각이 음수로 유지된다 — 09B 가 FAIL 하지 않는다."""
    assert QC.proj_error(-4.4, 2.0, 4.0) == pytest.approx(-4.4, abs=0.3)
    assert QC.proj_error(17.8, 2.0, 4.0) == pytest.approx(17.8, abs=0.3)     # 기존 거동 그대로


# ---------------------------------------------------------------- 08 컬
def test_curl_bottom_is_shared(built08):
    specs, _qcs, _ph = built08
    a, b = specs["08A_bottom"], specs["08B_bottom"]
    for k in ("hip", "shin", "torso", "arm_flex", "elbow", "bar_y_m", "bar_z_m"):
        assert a[k] == pytest.approx(b[k])


def test_curl_correct_side_passes(built08):
    _specs, qcs, _ = built08
    for tag in ("08B_bottom", "08B_top", "08A_bottom"):
        assert qcs[tag]["verdict"] == QC.PASS, (tag, qcs[tag]["fails"], qcs[tag]["warnings"])


def test_curl_drift_fails_upper_arm_and_elbow(built08):
    _specs, qcs, _ = built08
    q = qcs["08A_top"]
    assert q["verdict"] == QC.FAIL
    assert set(q["fails"]) == {"상완 전방각(어깨 굴곡)", "팔꿈치 굴곡"}


def test_curl_elbow_drift_is_the_discriminator(built08):
    _specs, qcs, ph = built08
    a, b = qcs["08A_top"]["proof"], qcs["08B_top"]["proof"]
    assert 28.0 <= a["shoulder_flexion_deg"] <= 35.0          # 카탈로그 A 범위
    assert 3.0 <= b["shoulder_flexion_deg"] <= 8.0            # 카탈로그 B 범위
    assert a["elbow_from_torso_mm"] - b["elbow_from_torso_mm"] > 80.0
    assert a["bar_y_mm"] > b["bar_y_mm"] + 25.0                 # A 의 바가 더 앞(+ = 몸 앞)
    assert ph["delta"]["bar_rise_mm"] > 40.0
    # 바른 컬의 끝 범위 팔꿈치 굴곡 130~145
    assert 130.0 <= b["elbow_flexion_deg"] <= 145.0


def test_curl_com_and_grip(built08):
    _specs, qcs, _ = built08
    for tag, q in qcs.items():
        assert q["com"]["margin_mm"] >= 20.0, tag             # 카탈로그 min_margin 20
        for s in ("Left", "Right"):
            g = q["grip"][s]
            assert -6.0 <= g["grip_contact_mm"] <= 4.0, (tag, s, g)
            assert g["wrap_mean_deg"] >= 100.0, (tag, s, g)


# ---------------------------------------------------------------- 09 RDL
def test_rdl_both_sides_pass(built09):
    _specs, qcs, _ = built09
    for tag in ("09A_bottom", "09B_bottom"):
        assert qcs[tag]["verdict"] == QC.PASS, (tag, qcs[tag]["fails"], qcs[tag]["warnings"])


def test_rdl_single_variable_is_knee_and_hip_travel(built09):
    _specs, qcs, ph = built09
    a, b = qcs["09A_bottom"], qcs["09B_bottom"]
    assert 40.0 <= a["knee"] <= 50.0 and 40.0 <= a["hip_back_mm"] <= 75.0
    assert 15.0 <= b["knee"] <= 25.0 and 150.0 <= b["hip_back_mm"] <= 210.0
    assert abs(a["bar"][2] - b["bar"][2]) < 0.003              # 같은 깊이
    assert abs(a["thigh_gap_mm"] - b["thigh_gap_mm"]) < 2.0    # 같은 바-다리 거리
    assert a["knee"] - b["knee"] > 20.0


def test_rdl_com(built09):
    _specs, qcs, _ = built09
    for tag, q in qcs.items():
        assert q["com"]["margin_mm"] >= 20.0, tag


# ---------------------------------------------------------------- 카탈로그·버텍스 그룹
def test_catalog_ids_and_ranges():
    if not os.path.exists(CATALOG):
        pytest.skip("catalog not built yet")
    d = json.load(open(CATALOG))
    ex = {e["no"]: e for e in d["exercises"]}
    assert ex["08"]["key"] == "curl_stand"
    assert ex["09"]["key"] == "rdl_hinge"
    assert ex["08"]["a_vs_b"]["variable_keys"] == ["shoulder_flexion_deg"]
    assert set(ex["09"]["a_vs_b"]["variable_keys"]) == {"knee_flexion_deg", "hip_travel_back_mm"}


@pytest.mark.parametrize("builder,keys", [("08", ("08A", "08B")), ("09", ("09A", "09B"))])
def test_hl_groups_exist(builder, keys):
    spec = json.load(open(os.path.join(AVSB, f"fc{builder}", f"specs_{builder}.json")))
    if not os.path.exists(VGROUPS):
        pytest.skip("vertex group dump missing")
    have = set(json.load(open(VGROUPS))["groups"])
    for tag, sp in spec.items():
        for color in ("red", "green"):
            miss = [g for g in (sp.get("hl", {}).get(color) or []) if g not in have]
            assert not miss, (tag, color, miss)


def test_specs_are_held_bars():
    for n in ("08", "09"):
        spec = json.load(open(os.path.join(AVSB, f"fc{n}", f"specs_{n}.json")))
        for tag, sp in spec.items():
            assert sp["bar_mode"] == "hold" and sp["bar_z_m"] > 0.3
            assert set(sp["grip_points"]) == {"Left", "Right"}
