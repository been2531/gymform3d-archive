"""플랭크(4점 엎드림) 공용 모듈 테스트 — `pytest work/avsb/shared/tests -q`

  · balance.ProneGeometry: 아래팔 **원뿔 표면** 접지·발끝 접지 (v1 은 축 중점 기준이라 팔꿈치가 파묻혔다)
  · qc.prone_checks: 플랭크 전용 QC 항목 — 좋은 자세는 전부 PASS, 나쁜 자세(A)는 의도 항목만 FAIL
  · grip.ground_preset / ground_metrics: 손바닥을 매트에 놓는 프리셋과 접지 수치
  · qc.attachment_checks(task="hold"): 들고 있는 바(로우·컬)의 기구 항목
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
sys.path.insert(0, SHARED)

import balance as BAL      # noqa: E402
import equipment as EQ     # noqa: E402
import grip as GR          # noqa: E402
import pose_bl as PB       # noqa: E402
import qc as QC            # noqa: E402
import skeleton as SK      # noqa: E402

PLANK = dict(hip=-9.0, shin=9.0, torso=0.0, head=8.0, arm_flex=77.3, arm_abd=8.0,
             elbow=88.0, wrist=0.0, ankle=-45.0, toe=0.0, leg_out=8.0, shin_out=0.0,
             foot_yaw=5.0, root_pitch=80.0, palm=[0.0, -1.0, 0.0], fingers="floor_flat",
             body_mass_kg=75.0, support_mode="four_point", profile="neutral")


@pytest.fixture(scope="module")
def geo():
    return BAL.ProneGeometry(SK.load())


@pytest.fixture(scope="module")
def plank_b(geo):
    return geo.evaluate(dict(PLANK))


# ---------------------------------------------------------------- 아래팔 원뿔 접지
def test_forearm_cone_surface_radius_profile(geo):
    """아래팔 반지름은 근위 > 원위 — 표면 최저점은 근위(팔꿈치) 쪽에 있다."""
    pos = {k: np.array(v, float) for k, v in
           BAL.fk_supine(geo.sk, dict(PLANK, root_pitch=77.0))[0].items()}
    sf = geo.forearm_surface(pos, "Left")
    assert 0.0 <= sf["t_min"] <= 0.35            # 근위부에서 바닥에 가장 가깝다
    assert sf["r_mm"] >= 45.0                    # 근위 반지름(≈52 mm)


def test_place_seats_forearm_surface_and_toes(plank_b):
    g = plank_b["contacts"]["gaps_mm"]
    for k in ("left_forearm", "right_forearm", "left_toe", "right_toe"):
        assert abs(g[k]) <= 3.0, (k, g[k])
    assert plank_b["contacts"]["n_in_contact"] == 4


def test_elbow_clears_the_floor(plank_b):
    """v1 은 팔꿈치 관절이 바닥 18 mm(살 반지름 55 mm)라 살이 37 mm 파묻혔다 — 지금은 관절이
    그보다 높다(표면이 닿는 높이)."""
    pos = plank_b["pos"]
    for s in ("Left", "Right"):
        assert float(pos[f"{s}ForeArm"][2]) * 1000.0 > 42.0      # v1: 18.4 mm


def test_body_line_is_within_standard_band(geo, plank_b):
    bl = geo.body_line_std(pos=plank_b["pos"])
    assert 175.0 <= bl <= 185.0


def test_hip_sag_drops_the_pelvis(geo, plank_b):
    a = geo.evaluate(dict(PLANK, hip=-25.0, shin=25.0, profile="lumbar_extended"))
    assert a["hip_height_mm"] < plank_b["hip_height_mm"] - 40.0
    assert geo.body_line_std(pos=a["pos"]) < geo.body_line_std(pos=plank_b["pos"]) - 5.0


# ---------------------------------------------------------------- 손 ↔ 매트
def test_ground_preset_maps_world_down_to_body_frame():
    p = GR.ground_preset("floor_flat", root_pitch=77.3)
    back = PB.q_apply(PB.rq(77.3, "x"), np.asarray(p["palm"], float))
    assert back[2] == pytest.approx(-1.0, abs=1e-6)      # 월드 아래 = 손바닥 법선
    assert p["fingers"] in sys.modules["finger_rig5"].PRESETS
    assert p["hand_roll"] == pytest.approx(14.0)


def test_ground_metrics_lift_and_penetration():
    g = GR.HandRig()
    side = "Left"
    fr = g.frame(side)
    wrist = fr["wrist"]
    hand_D = np.array([0.0, 0.0, 0.0, 1.0])              # 회전 없음(rest)
    n = -fr["N"]
    m0 = GR.ground_metrics(g, side, wrist, hand_D, n, preset="floor_flat", floor_z=0.0)
    m1 = GR.ground_metrics(g, side, wrist, hand_D, n, preset="floor_flat", floor_z=-0.10)
    assert m1["palm_gap_mm"] == pytest.approx(m0["palm_gap_mm"] + 100.0, abs=0.5)
    assert m1["finger_gap_mm"] == pytest.approx(m0["finger_gap_mm"] + 100.0, abs=0.5)
    for k in ("palm_gap_mm", "finger_gap_mm", "thumb_gap_mm", "knuckle_tilt_deg"):
        assert k in m0


# ---------------------------------------------------------------- QC 게이트
def test_prone_gate_all_pass_for_straight_line():
    m = dict(body_line_std=181.1, hip_offset_mm=-5.0, hip_height_mm=199.0,
             contacts={"gaps_mm": {"left_forearm": 2.1, "right_forearm": -2.1,
                                   "left_toe": 1.3, "right_toe": -1.4}},
             n_in_contact=4, elbow_flexion=86.9, forearm_up_deg=-2.0, humerus_vert_deg=0.1,
             elbow_shoulder_dy_mm=-1.0, knee_flexion=7.9,
             spine={"lumbar_flex_deg": 0.0, "bow_mm": 0.0},
             hand={"palm_gap_mm": -0.9, "finger_gap_mm": 1.2, "finger_penetration_mm": 0.0,
                   "knuckle_tilt_deg": 8.4},
             com={"margin_mm": 244.0})
    checks = QC.prone_checks(m, intent="straight")
    v, fails, warns = QC.prone_verdict(checks)
    assert v == QC.PASS, (fails, warns)


def test_prone_gate_flags_only_intended_items_for_hip_sag():
    m = dict(body_line_std=168.6, hip_offset_mm=-72.4, hip_height_mm=131.0,
             contacts={"gaps_mm": {"left_forearm": 1.6, "right_forearm": -1.6,
                                   "left_toe": 1.6, "right_toe": -1.9}},
             n_in_contact=4, elbow_flexion=87.0, forearm_up_deg=-1.9, humerus_vert_deg=0.1,
             elbow_shoulder_dy_mm=-1.0, knee_flexion=7.9,
             spine={"lumbar_flex_deg": -9.0, "bow_mm": -11.0},
             hand={"palm_gap_mm": -0.9, "finger_gap_mm": 1.3, "finger_penetration_mm": 0.0,
                   "knuckle_tilt_deg": 8.4},
             com={"margin_mm": 244.0})
    checks = QC.prone_checks(m, intent="hip_sag")
    v, fails, warns = QC.prone_verdict(checks)
    assert v == QC.FAIL
    assert set(fails) == {"몸통선(175~185°)", "골반 오프셋(어깨-발끝 선)"}


def test_prone_gate_catches_floating_hand_and_buried_finger():
    base = dict(body_line_std=180.0, hip_offset_mm=0.0, hip_height_mm=195.0,
                contacts={"gaps_mm": {"left_forearm": 0.0, "right_forearm": 0.0,
                                      "left_toe": 0.0, "right_toe": 0.0}},
                n_in_contact=4, elbow_flexion=88.0, forearm_up_deg=0.0, humerus_vert_deg=0.0,
                elbow_shoulder_dy_mm=0.0, knee_flexion=8.0, spine={},
                hand={"palm_gap_mm": 43.0, "finger_gap_mm": 46.0, "finger_penetration_mm": 0.0,
                      "knuckle_tilt_deg": 2.0},
                com={"margin_mm": 240.0})
    checks = QC.prone_checks(base, intent="straight")
    names = {c["name"]: c["level"] for c in checks}
    assert names["손바닥-바닥"] != QC.PASS        # v1: 손이 43 mm 떠 있었다
    assert names["손가락-바닥"] != QC.PASS

    bad = dict(base)
    bad["hand"] = dict(base["hand"], finger_penetration_mm=18.0, finger_gap_mm=-18.0)
    names = {c["name"]: c["level"] for c in QC.prone_checks(bad, intent="straight")}
    assert names["손가락이 바닥을 뚫음"] == QC.FAIL


# ---------------------------------------------------------------- 들고 있는 바
def test_hold_bar_attachment_checks():
    bar = EQ.Barbell(kind="olympic", plates=[10.0])
    bar.hold(axis_z_m=0.62, y_m=-0.55)
    pos = dict(LeftArm=np.array([0.18, -0.42, 1.05]), RightArm=np.array([-0.18, -0.42, 1.05]),
               Hips=np.array([0.0, 0.03, 0.62]), LeftUpLeg=np.array([0.1, 0.03, 0.61]),
               Spine=np.array([0.0, 0.02, 0.95]), Spine01=np.array([0.0, 0.02, 0.88]),
               LeftLeg=np.array([0.11, 0.10, 0.52]), LeftFoot=np.array([0.11, 0.06, 0.08]),
               RightLeg=np.array([-0.11, 0.10, 0.52]), RightFoot=np.array([-0.11, 0.06, 0.08]))
    checks = QC.attachment_checks(pos, bar, task="hold")
    names = {c["name"]: c for c in checks}
    assert "플레이트-바닥 여유" in names and "바 축 수평" in names and "바-몸통 여유(앞)" in names
    assert names["플레이트-바닥 여유"]["value"] > 0
    assert names["바 축 수평"]["level"] == QC.PASS
    # 바가 몸통 뒤(몸 속)에 있으면 FAIL
    bar.hold(axis_z_m=0.62, y_m=0.20)
    names2 = {c["name"]: c for c in QC.attachment_checks(pos, bar, task="hold")}
    assert names2["바-몸통 여유(앞)"]["level"] == QC.FAIL
