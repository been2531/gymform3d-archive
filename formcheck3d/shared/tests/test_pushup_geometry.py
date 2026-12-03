"""푸시업(11번) 공용 모듈 테스트 — `pytest work/avsb/shared/tests -q`

2026-12-03 1차 반려("누가봐도 손이랑 발목이랑 발이랑 다 이상한데?") 후속 v2:
  · balance.PushupGeometry — 손 축을 월드 수평으로(손목 폄) · 발가락을 펴서 발볼로 딛기
2026-12-03 2차 반려("넌 안이상해?") 후속 v3 — **팔·발의 3D 배치**:
  · 팔: pose_v4 의 `ua_dir`/`fa_dir`/`hand_dir` 로 위팔·전완을 따로 지정 → 어깨 외전 34°,
    팔꿈치는 몸통 뒤·옆, **손이 어깨 아래(−0.14 m)**. 평면 사슬은 손이 어깨보다 80 mm **앞**(얼굴 아래)이었다.
  · 발: 발끝이 머리 쪽이 아니라 **몸 바깥**을 향한다(`ankle` +20) — 종전 −45 는 발목을 54° **배굴곡**해
    복사뼈 뒤가 띠처럼 찌그러졌다.
  · qc.pushup_checks — 하단 깊이(팔꿈치 98~130°) 와 발 기울기(25~58°) 밴드를 실제 하단 기준으로 다시 잡았다.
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

ARM = dict(abduct=34.0, ua_drop=12.0, fore_tilt=22.0, hand_out=0.045)
PUSHUP = dict(hip=-4.0, shin=4.0, torso=0.0, head=-6.0, arm_flex=18.0, arm_abd=10.0,
              elbow=95.0, ankle=20.0, leg_out=8.0, shin_out=0.0, foot_yaw=5.0,
              fingers="floor_flat", body_mass_kg=75.0, support_mode="four_point",
              profile="neutral", ground="floor_flat", hand_roll=14.0, hand_roll_R=-14.0,
              arm=dict(ARM))


@pytest.fixture(scope="module")
def geo():
    return BAL.PushupGeometry(SK.load())


@pytest.fixture(scope="module")
def out(geo):
    return geo.evaluate(dict(PUSHUP))


# ---------------------------------------------------------------- 팔 (3D 사슬)
def test_arm_chain_is_3d_and_hand_sits_under_shoulder(out):
    """손이 어깨 **아래·약간 뒤** — 종전 평면 사슬은 손이 어깨보다 80 mm 앞(얼굴 아래)이었다."""
    P = {k: np.asarray(v, float) for k, v in out["pos"].items()}
    shoulder = 0.5 * (P["LeftArm"] + P["RightArm"])
    wrist = P["LeftHand"]
    el = P["LeftForeArm"]
    assert wrist[2] < shoulder[2] - 0.15                      # 손이 어깨보다 확실히 낮다
    assert 0.02 < float(wrist[1] - shoulder[1]) < 0.25        # 뒤(+y)로 0.02~0.25 m
    assert float(abs(el[0] - shoulder[0])) > 0.10             # 팔꿈치는 어깨보다 옆으로 나가 있다(외전)
    spec = out["spec"]
    for k in ("ua_dir", "fa_dir", "hand_dir"):
        assert len(spec[k]) == 3
    assert 20.0 <= float(ARM["abduct"]) <= 60.0


def test_elbow_flexion_matches_bottom_band(out):
    """팔꿈치 굽힘 = 하단 밴드(98~130°) — 어깨가 ~0.31 m 로 내려오는 실제 깊이."""
    lo, hi = QC.PUSHUP_LIMITS["elbow_flex"]
    assert lo <= float(out["elbow_flexion"]) <= hi
    assert float(out["elbow_flexion"]) == pytest.approx(112.0, abs=8.0)


def test_hand_axis_is_world_horizontal(out):
    """손바닥이 바닥에 눕는다 — 손(Hand) 축이 월드 수평(손목 폄 68°)."""
    pos = {k: np.asarray(v, float) for k, v in out["pos"].items()}
    spec = out["spec"]
    wrist, elbow = pos["LeftHand"], pos["LeftForeArm"]
    assert abs(float(wrist[2] - elbow[2])) > 0.15            # 손목은 팔꿈치보다 확실히 낮다
    assert 35.0 <= float(spec["wrist"]) <= 75.0              # 해부학적 손목 폄 범위


def test_palm_normal_points_to_floor(out):
    """손바닥 법선 목표 = 월드 −Z 를 root_pitch 로 되돌린 값."""
    from grip import _rot_x
    spec = out["spec"]
    n = _rot_x(float(spec["root_pitch"])) @ np.asarray(spec["palm"], float)
    assert float(n[2]) == pytest.approx(-1.0, abs=1e-6)


# ---------------------------------------------------------------- 발
def test_toes_lie_flat_and_point_away_from_head(out):
    """발끝은 **몸 바깥**(발끝 방향)으로 눕고, 발가락은 월드 수평으로 펴진다."""
    spec = out["spec"]
    assert spec["toe_flat"] is True
    assert spec["toe"] == pytest.approx(-float(spec["root_pitch"]), abs=0.5)
    pos = out["pos"]
    toe = np.asarray(pos["LeftToeBase"], float)
    ank = np.asarray(pos["LeftFoot"], float)
    assert float(toe[1] - ank[1]) > 0.05                     # 발끝이 머리 반대쪽(+y)으로
    _, D, _ = BAL.fk_supine(SK.load(), spec)
    q = np.asarray(D["LeftToeBase"], float)
    v = PB.q_apply(q, np.array([0.0, -1.0, 0.0]))
    assert abs(float(v[2])) < 0.02, v


def test_ankle_is_plantarflexed_not_crushed(out):
    """발목은 **플랜트플렉스**(발끝으로 딛기) — 종전 −45 는 54° 배굴곡이라 복사뼈가 찌그러졌다."""
    P = {k: np.asarray(v, float) for k, v in out["pos"].items()}
    shin = P["LeftLeg"] - P["LeftFoot"]
    foot = P["LeftToeBase"] - P["LeftFoot"]
    ang = math.degrees(math.acos(float(shin @ foot) / (np.linalg.norm(shin) * np.linalg.norm(foot))))
    assert 125.0 <= ang <= 165.0, ang                        # 선 자세 130° → 살짝 플랜트플렉스
    assert float(P["LeftFoot"][2] - P["LeftToeBase"][2]) > 0.06   # 발목이 발볼보다 높다(뒤꿈치 선다)


# ---------------------------------------------------------------- 접지 기준(메시 실측)
def test_contact_offsets_match_mesh_calibration(out):
    """손목−46 mm · ToeBase−46.9 mm — 11번 v3 메시 실측값(발끝을 돌려 눕힌 뒤 재측정)."""
    g = out["contacts"]["gaps_mm"]
    for k in ("left_hand", "right_hand", "left_toe", "right_toe"):
        assert abs(g[k]) <= 3.0, (k, g[k])
    assert out["contacts"]["n_in_contact"] == 4
    assert BAL.PushupGeometry.PALM_R_M == pytest.approx(0.046)
    assert BAL.PushupGeometry.TOE_FLAT_H_M == pytest.approx(0.0469)


def test_body_line_in_band(geo, out):
    assert 175.0 <= geo.body_line_std(pos=out["pos"]) <= 185.0


# ---------------------------------------------------------------- QC 게이트
def _m(**kw):
    base = dict(body_line_std=181.0, hip_offset_mm=-6.0, hip_height_mm=204.0, elbow_flexion=112.0,
                wrist_extension_deg=68.0, hand_shoulder_dy_mm=143.0,
                hand=dict(palm_gap_mm=-0.1, finger_gap_mm=4.8, finger_penetration_mm=0.0,
                          knuckle_tilt_deg=8.4),
                foot=dict(toe_gap_mm=-0.2, ball_gap_mm=-0.2, heel_lift_mm=84.0, foot_pitch_deg=39.0),
                com=dict(margin_mm=240.0))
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
             foot=dict(toe_gap_mm=-53.0, ball_gap_mm=-14.0, heel_lift_mm=2.0, foot_pitch_deg=70.0))
    verdict, fails, _w = QC.prone_verdict(QC.pushup_checks(bad, intent="straight"))
    assert verdict == "FAIL"
    assert any("손가락" in f for f in fails)
    assert any("발가락" in f for f in fails)
    assert any("뒤꿈치" in f for f in fails)


def test_pushup_checks_catch_crushed_dorsiflexed_foot():
    """종전 결함(발 70°·배굴곡)은 이제 밴드 밖 — 게이트가 다시는 통과시키지 않는다."""
    bad = _m(foot=dict(toe_gap_mm=0.0, ball_gap_mm=0.0, heel_lift_mm=60.0, foot_pitch_deg=70.0))
    verdict, fails, _w = QC.prone_verdict(QC.pushup_checks(bad, intent="straight"))
    assert verdict != "PASS"
