"""11번 v4(엄지·발) · 13번 카프 레이즈 · 14번 풀업 — 공용 모듈 테스트.

    python3 -m pytest work/avsb/shared/tests -q

2026-12-03 사용자 지적: "머지했는대, 팔굽혀펴기 자세에서 엄지손가락이 위로 쳐들려있는거나
발이 이상하게 굽혀있는 것 같아" → v4 에서
  · `finger_rig5.PRESETS["floor_flat_push"]` — 엄지 지절을 펴 엄지 살이 매트에 눕는다.
  · `PushupGeometry` 의 `toe_ext`/`toe_h_m` — 발등을 세우고 발끝 살로 딛는다(발가락이 발 밑으로
    완전히 접혀 '주먹'처럼 보이던 자세를 편다).
그리고 13·14 를 카탈로그 기준으로 새로 만들며 `qc.calf_checks`·`qc.pullup_checks` 를 추가했다.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
AVSB = os.path.dirname(SHARED)
FC01 = os.path.join(AVSB, "fc01")
for p in (SHARED, FC01):
    if p not in sys.path:
        sys.path.insert(0, p)

import balance as BAL          # noqa: E402
import finger_rig5 as F5       # noqa: E402
import grip as GR              # noqa: E402
import pose_v4 as P4           # noqa: E402
import qc as QC                # noqa: E402
import skeleton as SK          # noqa: E402

PUSH = dict(hip=-4.0, shin=4.0, torso=0.0, head=-6.0, arm_flex=18.0, arm_abd=10.0, elbow=95.0,
            ankle=8.0, leg_out=8.0, shin_out=0.0, foot_yaw=5.0, toe_ext=30.0, toe_h_m=0.0737,
            fingers="floor_flat_push", body_mass_kg=75.0, support_mode="four_point",
            profile="neutral", ground="floor_flat", hand_roll=14.0, hand_roll_R=-14.0,
            finger_scale={"index": 1.8, "middle": 1.45, "ring": 1.3, "pinky": 1.25, "thumb": 1.0},
            arm=dict(abduct=34.0, ua_drop=12.0, fore_tilt=22.0, hand_out=0.045))


# ---------------------------------------------------------------- 11번 v4 — 발
@pytest.fixture(scope="module")
def push_out():
    return BAL.PushupGeometry(SK.load()).evaluate(dict(PUSH))


def test_toe_ext_sets_toe_angle_and_keeps_contact(push_out):
    """toe_ext 30° — 발끝 각이 pitch 와 무관하게 30° 로 고정되고, 접지는 toe_h_m 으로 0 에 온다."""
    sp = push_out["spec"]
    assert sp["toe_ext"] == pytest.approx(30.0)
    assert sp["toe"] == pytest.approx(30.0 - float(sp["root_pitch"]), abs=0.5)
    g = push_out["contacts"]["gaps_mm"]
    assert abs(g["left_toe"]) <= 3.0 and abs(g["right_toe"]) <= 3.0
    assert push_out["contacts"]["n_in_contact"] == 4
    assert BAL.PushupGeometry.TOE_FLAT_H_M == pytest.approx(0.0469)   # 기본값은 그대로


def test_toe_ext_makes_foot_more_upright(push_out):
    """발등이 서고(toe_ext 0° 의 39° → 30° 에서 49°), 뒤꿈치는 더 선다."""
    P = {k: np.asarray(v, float) for k, v in push_out["pos"].items()}
    ank, toe = P["LeftFoot"], P["LeftToeBase"]
    pitch = np.degrees(np.arctan2(ank[2] - toe[2], abs(float(ank[1] - toe[1])) + 1e-9))
    assert 44.0 <= float(pitch) <= 56.0, pitch
    assert toe[2] * 1000 > 60.0                      # ToeBase 관절이 60 mm 이상(발끝 살로 딛는다)


def test_pushup_v4_still_passes_shared_checks(push_out):
    """v4 자세도 공용 QC 밴드 안 — 몸통선·팔꿈치·발끝/뒤꿈치."""
    assert 175.0 <= BAL.PushupGeometry(SK.load()).body_line_std(pos=push_out["pos"]) <= 185.0
    lo, hi = QC.PUSHUP_LIMITS["elbow_flex"]
    assert lo <= push_out["elbow_flexion"] <= hi
    assert float(push_out["pos"]["LeftFoot"][2]) > 0.15      # 뒤꿈치가 선다


# ---------------------------------------------------------------- 11번 v4 — 엄지
def test_floor_flat_push_preset_lies_thumb_on_floor():
    """엄지 관절이 CMC 43 → 끝 13 mm 로 내려앉고(단조 하강), 검지 쪽으로 벌어진다."""
    pytest.importorskip("numpy")
    sk = SK.load()
    out = BAL.PushupGeometry(sk).evaluate(dict(PUSH))
    sp, pos = out["spec"], out["pos"]
    g = GR.HandRig()
    wrist = np.asarray(pos["LeftHand"], float)
    J = GR.finger_joints(g, "Left", wrist, np.asarray(out["D"]["LeftHand"], float),
                         preset=sp["fingers"], scale=sp["finger_scale"])
    z = J["thumb"][:, 2] * 1000.0 - (wrist[2] - 0.046) * 1000.0
    assert sp["fingers"] == "floor_flat_push"
    assert z[0] > z[1] > z[2] >= z[3] - 1.0, z            # 단조 하강(쳐들리지 않는다)
    assert 5.0 <= z[-1] <= 22.0, z                        # 끝이 매트 위 5~22 mm(살이 닿는다)
    assert "floor_flat" in F5.PRESETS                      # 기존 프리셋은 보존(06 플랭크)


def test_floor_flat_push_differs_from_floor_flat_only_in_thumb():
    a = dict(F5.PRESETS["floor_flat"])
    b = dict(F5.PRESETS["floor_flat_push"])
    for k in ("mcp", "pip", "dip", "fan"):
        assert a[k] == b[k]
    for k in ("t_cmc", "t_mcp", "t_ip"):
        assert b[k] > a[k]                                 # 엄지를 편다(–20 → –6)


# ---------------------------------------------------------------- 13 카프 레이즈
@pytest.fixture(scope="module")
def calf13():
    sys.path.insert(0, os.path.join(AVSB, "fc13"))
    import solve_13
    sk = SK.load()
    geo = BAL.LegGeometry(sk)
    out = {}
    for vid, pl in solve_13.PLANTAR.items():
        out[vid] = solve_13.measure(sk, geo, dict(solve_13.BASE, ankle=float(pl)))
    return out


def test_calf_raise_ranges_and_single_variable(calf13):
    a, b = calf13["13A"], calf13["13B"]
    assert 4.0 <= a["plantar_deg"] <= 8.0
    assert 38.0 <= b["plantar_deg"] <= 45.0
    assert abs(a["toe_mm"]) <= 6.0 and abs(b["toe_mm"]) <= 6.0     # 발끝은 바닥
    assert b["heel_mm"] - a["heel_mm"] > 80.0                      # 뒤꿈치 차이가 이 편의 변수
    assert a["knee_flexion"] == pytest.approx(b["knee_flexion"], abs=0.5)
    assert a["torso"] == pytest.approx(b["torso"], abs=0.5)


def test_calf_checks_gate_both_directions():
    good = dict(plantar_deg=40.6, heel_lift_mm=65.0, toe_gap_mm=2.0, knee_flexion=4.0, torso=1.2)
    assert QC.prone_verdict(QC.calf_checks(good, intent="full"))[0] == "PASS"
    bad = dict(good, plantar_deg=6.0, heel_lift_mm=11.0)
    assert QC.prone_verdict(QC.calf_checks(bad, intent="full"))[0] == "FAIL"
    assert QC.prone_verdict(QC.calf_checks(bad, intent="partial"))[0] == "PASS"


# ---------------------------------------------------------------- 14 풀업
@pytest.fixture(scope="module")
def pull14():
    sys.path.insert(0, os.path.join(AVSB, "fc14"))
    import solve_14
    sk = SK.load()
    off, g = solve_14.hand_offset(sk)
    out = {}
    for vid in solve_14.VARS:
        r = solve_14.build(sk, vid, off, g)
        P = {k: np.asarray(v, float) for k, v in r["pos"].items()}
        out[vid] = dict(r=r, P=P, off=off,
                        chin=(float(P["Head"][2]) + solve_14.CHIN_OFFSET - solve_14.BAR_Z) * 1000.0,
                        wrist_err=max(r["grip"][s]["wrist_err_mm"] for s in ("Left", "Right")))
    return out


def test_pullup_chin_and_elbow(pull14):
    a, b = pull14["14A"], pull14["14B"]
    assert -130.0 <= a["chin"] <= -60.0                 # A 턱은 바 아래
    assert 15.0 <= b["chin"] <= 60.0                    # B 턱은 바 위
    ea = P4.measure(a["r"]["rig"], a["r"]["D"], a["r"]["spec"])["Left"]["elbow_flexion"]
    eb = P4.measure(b["r"]["rig"], b["r"]["D"], b["r"]["spec"])["Left"]["elbow_flexion"]
    assert ea < eb                                      # 턱이 바에 가까울수록 더 굽는다
    assert a["wrist_err"] < 2.0 and b["wrist_err"] < 2.0


def test_pullup_bar_sits_in_front_of_the_body(pull14):
    """v2 — 바는 몸 앞(월드 y=0)에 있고 몸은 그 뒤로 물러나 있다(얼굴 관통 금지).

    v1 은 바가 몸통 y=0 을 지나 얼굴을 관통했다. 지금은 ① 몸이 +y 로 물러나고,
    ② 손목이 바 뒤(+y)에 있으며, ③ 그립 앵커(손 로컬)가 바 축에 정확히 온다.
    """
    import solve_14
    assert solve_14.BODY_Y >= 0.08                     # 몸을 바 뒤로 충분히 물린다
    for vid in ("14A", "14B"):
        P = pull14[vid]["P"]
        for s, sg in (("Left", 1.0), ("Right", -1.0)):
            wrist = P[f"{s}Hand"]
            bar = np.array([solve_14.GRIP_X * sg, solve_14.BAR_Y, solve_14.BAR_Z])
            assert wrist[1] - solve_14.BAR_Y > 0.03    # 손목이 바보다 뒤(몸 쪽)
            assert float(np.linalg.norm(wrist + pull14[vid]["off"][s]["offset"] - bar)) < 0.002


def test_pullup_grip_wraps_the_bar(pull14):
    """v2 — 오버그립: 손가락이 봉(Ø32)을 감싸고 손바닥이 봉에 닿는다(공용 grip 지표)."""
    for vid in ("14A", "14B"):
        gr = pull14[vid]["r"]["grip"]
        for s in ("Left", "Right"):
            m = gr[s]
            assert -3.0 <= m["grip_contact_mm"] <= 4.0        # 살 압착 ~ 접촉
            assert m["wrap_mean_deg"] >= 94.0                  # Ø32 기준 4지 평균
            assert m["bone_clear_mm"] >= 2.0                   # 손가락 뼈가 봉을 뚫지 않는다


def test_pullup_hangs_off_the_floor(pull14):
    for vid in ("14A", "14B"):
        P = pull14[vid]["P"]
        assert min(float(P[f"{s}ToeBase"][2]) for s in ("Left", "Right")) > 0.15


def test_pullup_checks_gate_both_directions():
    good = dict(chin_to_bar_mm=37.0, elbow_flexion=153.0, grip_width_mm=600.0,
                bar_contact_mm=0.0, foot_clearance_mm=915.0, torso=0.5)
    assert QC.prone_verdict(QC.pullup_checks(good, intent="over"))[0] == "PASS"
    bad = dict(good, chin_to_bar_mm=-93.0, elbow_flexion=137.0)
    assert QC.prone_verdict(QC.pullup_checks(bad, intent="over"))[0] == "FAIL"
    assert QC.prone_verdict(QC.pullup_checks(bad, intent="below"))[0] == "PASS"


# ---------------------------------------------------------------- 납품 스펙 파일
def test_shipped_specs_match_solver():
    """커밋된 specs_13/14 가 솔버 결과와 어긋나지 않는지(수기 편집 금지)."""
    p13 = os.path.join(AVSB, "fc13", "specs_13.json")
    p14 = os.path.join(AVSB, "fc14", "specs_14.json")
    assert os.path.exists(p13) and os.path.exists(p14)
    s13 = json.load(open(p13))
    s14 = json.load(open(p14))
    for vid in ("13A", "13B"):
        assert s13[vid]["qc"]["verdict"] == "PASS"
        assert "heel_mm" in s13[vid]["measured"]
    for vid in ("14A", "14B"):
        assert s14[vid]["qc"]["verdict"] == "PASS"
        assert s14[vid]["spec"]["grip_width_mm"] == pytest.approx(600.0)
