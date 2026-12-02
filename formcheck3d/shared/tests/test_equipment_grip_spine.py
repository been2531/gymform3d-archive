"""공용 기구·그립·척추·합성 CoM 모듈 테스트 (03~14 공통).

    python3 -m pytest work/avsb/shared/tests -q

검사하는 것
  A. 기구 규격·배치     equipment.py  — 450 mm 플레이트면 축 z=225 mm, 플레이트 하단 z=0
  B. 합성 CoM           com_validator.py — 몸 + 바 질량이 질량비대로 CoM 을 옮기는가
  C. 척추 분절          spine.py — 누적 각 보존(어깨선 고정) + 요추 굴곡·곡률 실측
  D. 그립 접촉          grip.py — 앵커 규칙·지름별 스케일·접촉/허공 판정
  E. 팔 IK              prop_ik.py — 해석 IK 가 FK 와 같은 몸을 쓰는가(왕복 오차)
  F. 기구 QC 게이트     qc.py — 바 접지·정강이 거리·중족부·그립 항목이 붙는가
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import com_validator as CV      # noqa: E402
import equipment as EQ          # noqa: E402
import grip as GR               # noqa: E402
import prop_ik as IK            # noqa: E402
import qc as QC                 # noqa: E402
import skeleton as SK           # noqa: E402
import spine as SP              # noqa: E402


@pytest.fixture(scope="module")
def sk():
    return SK.load()


@pytest.fixture(scope="module")
def hand():
    return GR.HandRig()


# ---------------------------------------------------------------- A. 기구
def test_barbell_olympic_geometry():
    b = EQ.Barbell(plates=[20])
    assert abs(b.total_mass_kg - 60.0) < 1e-9            # 20 kg 바 + 좌우 20
    assert abs(b.axis_z_m() - 0.225) < 1e-9              # 450 mm 플레이트 → 축 225 mm
    assert abs(EQ.plate_floor_gap_mm(b)) < 1e-9          # 플레이트 하단 = 바닥
    assert abs(b.shaft_radius_m - 0.014) < 1e-9          # 샤프트 28 mm
    assert EQ.describe(b).startswith("olympic")


def test_barbell_placement_and_grips():
    b = EQ.Barbell(plates=[20])
    b.place(y_m=-0.06)
    g = b.grips(480)
    assert abs(g["Left"][0] - 0.24) < 1e-9 and abs(g["Right"][0] + 0.24) < 1e-9
    assert abs(g["Left"][1] + 0.06) < 1e-9 and abs(g["Left"][2] - 0.225) < 1e-9
    # 그립 폭이 매끈 구역(1310 mm) 안에 있어야 손이 너클에 걸리지 않는다
    assert 480.0 <= b.smooth_zone_mm()


def test_barbell_plates_stack_outward():
    b = EQ.Barbell(plates=[25, 20, 10])
    st = b.sleeve_positions()
    xs = [p["x_center"] for p in st["Left"]]
    assert xs == sorted(xs) and all(x > 0.65 for x in xs)      # 슬리브 안쪽(655 mm)부터 바깥으로
    assert sorted(p["x_center"] for p in st["Right"]) == sorted(-x for x in xs)


def test_barbell_custom_load_and_spec():
    b = EQ.from_spec(dict(kind="barbell", variant="olympic", plates_kg=[10, 5]))
    assert abs(b.total_mass_kg - 50.0) < 1e-9
    assert abs(b.axis_z_m() - 0.1625) < 1e-9     # 10 kg(325 mm) 이 가장 큰 판 → 축 162.5 mm
    b3 = EQ.from_spec(dict(kind="barbell", variant="olympic", plates_kg=[15]))
    assert abs(b3.axis_z_m() - 0.225) < 1e-9     # 15 kg 범퍼는 450 mm → 225 mm
    b2 = EQ.Barbell(kind="deadlift", plates=[20])
    assert abs(b2.shaft_radius_m - 0.0135) < 1e-9  # 데드리프트 바 27 mm


def test_bench_and_pullup():
    # 표준 플랫 벤치 높이 = 450 mm (04 브리프 · 실제 상업용 벤치 430~460 mm 의 기준값).
    # 430 → 450 으로 올렸다: 5점 접지·발바닥 접지가 동시에 성립하는 높이가 450 이다.
    bench = EQ.Bench()
    assert abs(bench.top_z_m - 0.45) < 1e-9
    pad = bench.pad_surface(y_m=0.0)
    assert pad["z_m"] == pytest.approx(0.45) and pad["width_m"] == pytest.approx(0.30)
    assert pad["y_span_m"][1] - pad["y_span_m"][0] == pytest.approx(1.20)
    pb = EQ.PullupBar()
    assert pb.axis()["point"][2] == pytest.approx(2.4)
    assert pb.grips(480)["Left"][2] == pytest.approx(2.4)


def test_bar_mesh_primitives():
    b = EQ.Barbell(plates=[20, 20])
    prims = b.mesh_primitives()
    names = [p["name"] for p in prims]
    assert "shaft" in names and "sleeve_Left" in names and "plate_Left_0" in names
    shaft = [p for p in prims if p["name"] == "shaft"][0]
    assert shaft["radius_m"] == pytest.approx(0.014)
    plates = [p for p in prims if p["name"].startswith("plate_")]
    assert max(p["radius_m"] for p in plates) == pytest.approx(0.225)
    assert min(p["center"][2] for p in plates) - max(p["radius_m"] for p in plates) == pytest.approx(0.0)


def test_shin_gap_sign():
    """정강이 앞(-Y)에 바가 있으면 +, 뒤에 있으면 −."""
    pos = {"LeftLeg": np.array([0.12, 0.02, 0.52]), "LeftFoot": np.array([0.14, 0.05, 0.12])}
    bar = EQ.Barbell(plates=[20])
    bar.place(y_m=-0.03)          # 정강이보다 앞
    assert EQ.shin_bar_gap(pos, bar) > 0
    bar.place(y_m=0.20)           # 정강이 뒤
    assert EQ.shin_bar_gap(pos, bar) < 0


# ---------------------------------------------------------------- B. 합성 CoM
def _standing_pose():
    return CV._rig_pose(torso=4, arm=5)


def test_composite_com_shifts_by_mass_ratio():
    P = _standing_pose()
    bar_pt = [0.0, -0.05, 0.24]                       # 앞(-Y) 쪽에 놓인 60 kg 바
    r = CV.composite_com(P, load=[dict(mass_kg=60.0, pos=bar_pt)], body_mass_kg=75.0)
    assert r["shift_mm"] > 10.0                       # 합성 CoM 이 바 쪽으로 당겨진다
    # 질량비: Δ = m/(M+m) × 레버(맨몸 CoM → 바 위치)
    lever_mm = (-bar_pt[1]) * 1000.0 - r["body_ap_mm"]
    expect = 60.0 / (75.0 + 60.0) * lever_mm
    assert r["shift_mm"] == pytest.approx(expect, abs=1.0)
    assert r["mass_kg"] == pytest.approx(135.0)


def test_bar_alignment_measures_three_references():
    P = _standing_pose()
    bar = EQ.Barbell(plates=[20])
    bar.place(y_m=-0.02)
    r = CV.bar_alignment(P, CV.total_com(P)[0], bar)
    assert r["bar_ap_mm"] == pytest.approx(20.0, abs=0.1)      # 앞(-Y=-0.02) → ap +20
    assert abs(r["com_to_bar_mm"]) < 10.0                        # 서 있는 자세의 CoM 은 바 높이와 거의 같은 앞뒤
    assert r["shoulder_above_bar_mm"] > 500                    # 서 있는 자세


# ---------------------------------------------------------------- C. 척추
def test_spine_chain_preserves_shoulder_line():
    t = 45.0
    n = SP.chain(t, "neutral")
    f = SP.chain(t, "lumbar_flexed")
    assert abs(n["_sum_delta"]) < 1e-9
    assert abs(f["_sum_delta"]) < 1e-9
    assert abs(n["Spine"] - f["Spine"]) < 1e-9          # 어깨선(Spine) 방향 보존 = 단일변수
    assert f["Hips"] < n["Hips"] - 10.0                 # 골반은 덜 돌아간다
    assert f["Spine02"] < n["Spine02"]                  # 요추 하단은 더 굽는다(상대)
    assert n == dict(SP.chain(t, "neutral"))


def test_spine_measure_neutral_vs_flexed(sk):
    spec = dict(hip=72, shin=28, torso=46, head=-42, arm_flex=3, arm_abd=2, elbow=3,
                ankle=0, toe=0, leg_out=10, shin_out=0, foot_yaw=7, pelvis=0)
    out = {}
    for prof in ("neutral", "lumbar_flexed"):
        rig = SK._RigStub(sk.head)
        D = SP.apply(SK.P4.solve(rig, spec), 46.0, prof)
        out[prof] = SP.measure(rig.apply(D), 46.0)
    assert out["neutral"]["lumbar_flex_deg"] < 10.0
    assert out["lumbar_flexed"]["lumbar_flex_deg"] > 15.0
    assert abs(out["lumbar_flexed"]["bow_mm"]) > abs(out["neutral"]["bow_mm"]) + 5.0
    assert out["lumbar_flexed"]["radius_m"] < out["neutral"]["radius_m"]


def test_spine_gate_levels():
    neutral = dict(lumbar_flex_deg=4.0, bow_mm=5.0, thoracic_flex_deg=3.0)
    flexed = dict(lumbar_flex_deg=20.0, bow_mm=25.0, thoracic_flex_deg=3.0)
    assert all(c["level"] == "PASS" for c in SP.checks(neutral, intent="neutral"))
    assert all(c["level"] == "PASS" for c in SP.checks(flexed, intent="flexed"))
    bad = SP.checks(neutral, intent="flexed")
    assert any(c["level"] == "FAIL" for c in bad)
    sep = SP.ab_separation(flexed, neutral, controls={"무릎": (72.0, 72.0, 3.0)})
    assert all(c["level"] == "PASS" for c in sep)


# ---------------------------------------------------------------- D. 그립
def test_anchor_rule_and_scale(hand):
    c = hand.cal_of("Left")
    for r in (0.0125, 0.014, 0.016):
        a = hand.anchor_local("Left", r)
        fr = hand.frame("Left")
        u = float((a - fr["wrist"]) @ fr["F"])
        n = float((a - fr["wrist"]) @ fr["N"])
        assert u == pytest.approx(c["mcp_u"] - 0.006, abs=1e-6)
        assert n == pytest.approx(c["palm_n"] - r, abs=1e-6)
    assert GR.scale_for(25) < GR.scale_for(28) < GR.scale_for(32)


def test_finger_curl_moves_tip_palmar(hand):
    fr = hand.frame("Left")
    wrist = fr["wrist"]
    ident = np.array([0, 0, 0, 1.0])
    openj = GR.finger_joints(hand, "Left", wrist, ident, preset="relaxed_open", scale=1.0)
    grip = GR.finger_joints(hand, "Left", wrist, ident, preset="bar_grip", scale=0.92)
    for name in ("index", "middle", "ring", "pinky"):
        tip0 = float((openj[name][-1] - wrist) @ fr["N"])
        tip1 = float((grip[name][-1] - wrist) @ fr["N"])
        assert tip1 < tip0 - 0.02        # 손등(n) 쪽에서 손바닥(-n) 쪽으로 2 cm 이상 말린다


def test_grip_metrics_contact_and_float(hand):
    side = "Left"
    r = 0.014
    fr = hand.frame(side)
    ident = np.array([0, 0, 0, 1.0])
    j = GR.finger_joints(hand, side, fr["wrist"], ident, preset="bar_grip", scale=GR.scale_for(28))
    axis = hand.anchor_axes(side)["axis_dir"]
    c = hand.anchor_local(side, r)
    m = GR.metrics(hand, side, j, c, axis, r)
    assert abs(m["grip_contact_mm"]) <= 4.0          # 손바닥에 닿는다
    assert m["bone_clear_mm"] > 2.0                  # 뼈는 바를 뚫지 않는다
    assert m["wrap_mean_deg"] > 105.0
    # 바를 손바닥 쪽으로 20 mm 밀면 파묻힘(음수)
    m2 = GR.metrics(hand, side, j, c + fr["N"] * 0.02, axis, r)
    assert m2["grip_contact_mm"] < -5.0
    # 손가락 쪽으로 30 mm 밀면 허공(양수)
    m3 = GR.metrics(hand, side, j, c - fr["N"] * 0.03, axis, r)
    assert m3["palm_gap_mm"] > 20.0
    assert all(ck["level"] == "PASS" for ck in GR.gate(m))


def test_grip_both_hands_symmetric(hand):
    for side in ("Left", "Right"):
        c = hand.cal_of(side)
        assert c["mcp_u"] == pytest.approx(0.1215, abs=2e-3)
        assert c["palm_n"] < 0 and c["finger_r"] > 0.008


# ---------------------------------------------------------------- E. 팔 IK
def test_arm_solve_roundtrip():
    S = np.array([0.18, 0.02, 0.86])
    L1, L2 = 0.28422, 0.25555
    for tgt in ([0.24, -0.05, 0.36], [0.30, 0.05, 0.55], [0.20, -0.20, 0.62]):
        sol = IK.arm_solve(S, np.array(tgt), L1, L2, side="Left")
        assert sol["reachable"]
        w, _, _ = IK.arm_forward(S, sol["arm_flex"], sol["arm_abd"], sol["elbow"], L1, L2)
        assert np.linalg.norm(w - np.array(tgt)) * 1000 < 0.5
        assert sol["residual_mm"] < 0.5


def test_arm_solve_unreachable_is_reported():
    S = np.array([0.18, 0.02, 1.40])
    sol = IK.arm_solve(S, np.array([0.24, 0.0, 0.20]), 0.28422, 0.25555)
    assert not sol["reachable"]
    assert sol["residual_mm"] > 100


def test_dir_at_matches_pose_v4():
    import pose_v4 as P4
    for f in (0.0, 30.0, 77.0):
        a = IK.dir_at(f, 0.1)
        # pose_v4 내부 dir_at 과 같은 규약: [lat, -sin, -cos] 정규화
        b = np.array([0.1, -math.sin(math.radians(f)), -math.cos(math.radians(f))])
        b = b / np.linalg.norm(b)
        assert np.allclose(a, b)


# ---------------------------------------------------------------- F. 기구 QC
def test_attachment_checks_appear():
    P = _standing_pose()
    bar = EQ.Barbell(plates=[20])
    bar.place(y_m=-0.03)
    checks = QC.attachment_checks(P, bar)
    names = [c["name"] for c in checks]
    for n in ("플레이트 바닥 접지", "바-정강이 수평거리", "바-중족부 정렬", "견갑골-바 수직 정렬"):
        assert n in names
    # 존재하는 필수 키
    for c in checks:
        assert {"name", "value", "limit", "level", "group"} <= set(c)
    met = QC.bar_metrics(P, bar)
    assert met["axis_z_mm"] == pytest.approx(225.0)
    assert met["plate_floor_gap_mm"] == pytest.approx(0.0, abs=0.01)


def test_qc_evaluate_accepts_bar_without_breaking(sk):
    """기존 evaluate 경로(01·02)가 bar 없이도 그대로 동작해야 한다(회귀 방지)."""
    import balance as BAL
    import env_model as EM
    spec = dict(schema="pose_spec/v2", id="01B", exercise="squat", variant="B",
                subject=dict(mass_kg=75.0),
                env=dict(shoes=dict(heel_height_mm=0.0),
                         stance=dict(width_mm=300, leg_out_deg=12.0, foot_yaw_deg=8.0, shin_out_deg=0.0)),
                contact_anchors=dict(mode="dual_foot"),
                task=dict(depth=dict(type="hip_below_knee_mm", value=45.0)),
                rom_constraint=dict(overrides=dict(ankle_df=34.0)))
    prob = EM.resolve(spec, skeleton=sk)
    g, diag, _ = BAL.solve(prob, sk=sk)
    q1 = QC.evaluate(prob, g)
    assert "verdict" in q1
    bar = EQ.Barbell(plates=[20])
    bar.place(y_m=-0.03)
    q2 = QC.evaluate(prob, g, bar=bar)
    assert len(q2["checks"]) > len(q1["checks"])
    assert q2["metrics"]["bar"]["axis_z_mm"] == pytest.approx(225.0)
