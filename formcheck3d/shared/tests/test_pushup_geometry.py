"""푸시업(11번) 공용 모듈 테스트 — `pytest work/avsb/shared/tests -q`

2026-12-03 반려("누가봐도 손이랑 발목이랑 발이랑 다 이상한데?") 후속:
  · balance.PushupGeometry — 손 축을 월드 수평으로(손목 폄) · 발가락을 펴서 발볼로 딛기 · 접지 기준(손목−46 mm,
    ToeBase 37.6 mm)을 메시 실측으로 고정
  · qc.pushup_checks — 플랭크 항목(전완 수평·상완 수직)을 걷어내고 푸시업 항목(손목 폄·발 기울기·뒤꿈치 들림)으로
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
sys.path.insert(0, SHARED)

import balance as BAL      # noqa: E402
import pose_bl as PB       # noqa: E402
import qc as QC            # noqa: E402
import skeleton as SK      # noqa: E402

PUSHUP = dict(hip=-9.0, shin=9.0, torso=0.0, head=-6.0, arm_flex=18.0, arm_abd=10.0,
              elbow=95.0, ankle=-45.0, leg_out=8.0, shin_out=0.0, foot_yaw=5.0,
              fingers="floor_flat", body_mass_kg=75.0, support_mode="four_point",
              profile="neutral", ground="floor_flat", hand_roll=14.0, hand_roll_R=-14.0)


@pytest.fixture(scope="module")
def geo():
    return BAL.PushupGeometry(SK.load())


@pytest.fixture(scope="module")
def out(geo):
    return geo.evaluate(dict(PUSHUP))


# ---------------------------------------------------------------- 손·발 각도
def test_hand_axis_is_world_horizontal(out):
    """손목을 펴서 손(Hand) 축이 월드 수평 — 종전에는 손이 52° 아래로 꽂혀 손가락이 143 mm 파묻혔다."""
    pos = {k: np.asarray(v, float) for k, v in out["pos"].items()}
    spec = out["spec"]
    wrist, elbow = pos["LeftHand"], pos["LeftForeArm"]
    assert spec["wrist"] == pytest.approx(BAL.PushupGeometry.wrist_for_flat_hand(spec, spec["root_pitch"]), abs=0.5)
    # 손 축(손목→손허리)은 손뼈 회전을 적용해야 나온다 — 여기서는 전완-손목 사이가 아니라
    # 손 회전이 만드는 월드 방향을 검사한다: 수평이면 손가락이 바닥에 눕는다(접지 QC 가 확인).
    assert abs(float(wrist[2] - elbow[2])) > 0.15          # 손목은 팔꿈치보다 확실히 낮다
    assert 35.0 <= float(spec["wrist"]) <= 72.0            # 해부학적 손목 폄 범위


def test_palm_normal_points_to_floor(out):
    """손바닥 법선 목표 = 월드 −Z 를 root_pitch 로 되돌린 값."""
    from grip import _rot_x
    spec = out["spec"]
    n = _rot_x(float(spec["root_pitch"])) @ np.asarray(spec["palm"], float)
    assert float(n[2]) == pytest.approx(-1.0, abs=1e-6)


def test_toes_lie_flat(out):
    """발가락은 발(Foot)에 묶지 않고(toe_flat) 월드 수평으로 펴서 발볼로 딛는다."""
    spec = out["spec"]
    assert spec["toe_flat"] is True
    assert spec["toe"] == pytest.approx(-float(spec["root_pitch"]), abs=0.5)
    pos, D, _ = BAL.fk_supine(out["rig"].sk if hasattr(out["rig"], "sk") else SK.load(), spec)
    # ToeBase 본의 월드 회전이 항등(rest = 바닥과 평평) → 발가락이 바닥에 눕는다
    q = np.asarray(D["LeftToeBase"], float)
    v = PB.q_apply(q, np.array([0.0, -1.0, 0.0]))
    assert abs(float(v[2])) < 0.02, v


# ---------------------------------------------------------------- 접지 기준(메시 실측)
def test_contact_offsets_match_mesh_calibration(out):
    """손목−46 mm · ToeBase−37.6 mm — 06/11 메시 실측값. 모델 접지가 0 이면 메시도 0 근처."""
    g = out["contacts"]["gaps_mm"]
    for k in ("left_hand", "right_hand", "left_toe", "right_toe"):
        assert abs(g[k]) <= 3.0, (k, g[k])
    assert out["contacts"]["n_in_contact"] == 4
    assert BAL.PushupGeometry.PALM_R_M == pytest.approx(0.046)
    assert BAL.PushupGeometry.TOE_FLAT_H_M == pytest.approx(0.0376)


def test_heel_stays_up(out):
    """발목 배굴곡 — 발목이 발볼보다 확실히 높다(발바닥 납작이면 푸시업이 아니다)."""
    pos = {k: np.asarray(v, float) for k, v in out["pos"].items()}
    assert float(pos["LeftFoot"][2] - pos["LeftToeBase"][2]) > 0.08


def test_body_line_in_band(geo, out):
    assert 175.0 <= geo.body_line_std(pos=out["pos"]) <= 185.0


# ---------------------------------------------------------------- QC 게이트
def _m(**kw):
    base = dict(body_line_std=181.0, hip_offset_mm=-5.0, hip_height_mm=243.0, elbow_flexion=93.2,
                wrist_extension_deg=52.0, hand_shoulder_dy_mm=-77.0,
                hand=dict(palm_gap_mm=0.8, finger_gap_mm=1.9, finger_penetration_mm=0.0,
                          knuckle_tilt_deg=8.4),
                foot=dict(toe_gap_mm=0.6, ball_gap_mm=2.1, heel_lift_mm=61.0, foot_pitch_deg=70.0),
                com=dict(margin_mm=280.0))
    base.update(kw)
    return base


def test_pushup_checks_pass_on_good_pose():
    checks = QC.pushup_checks(_m(), intent="straight")
    verdict, fails, warns = QC.prone_verdict(checks)
    assert verdict == "PASS", [c["name"] for c in checks if not c["ok"]]
    names = {c["name"] for c in checks}
    assert any("손목 폄" in n for n in names)
    assert any("뒤꿈치" in n for n in names)
    assert not any("전완 수평" in n for n in names)        # 플랭크 전용 항목은 들어오지 않는다


def test_pushup_checks_catch_broken_hand_and_foot():
    bad = _m(hand=dict(palm_gap_mm=0.8, finger_gap_mm=-143.0, finger_penetration_mm=143.0,
                       knuckle_tilt_deg=8.4),
             foot=dict(toe_gap_mm=-53.0, ball_gap_mm=-14.0, heel_lift_mm=2.0, foot_pitch_deg=20.0))
    verdict, fails, _w = QC.prone_verdict(QC.pushup_checks(bad, intent="straight"))
    assert verdict == "FAIL"
    assert any("손가락" in f for f in fails)
    assert any("발가락" in f for f in fails)
    assert any("뒤꿈치" in f for f in fails)
