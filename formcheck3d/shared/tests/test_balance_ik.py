"""01~14 공용 밸런스 IK 모듈 단위 테스트.

검사하는 것(브리프 항목별):

  A. 해석 골격이 **렌더 리그와 같은 몸**인가          → skeleton.py
     (다르면 "솔버는 맞다는데 렌더는 다르다"가 되고, 그 차이는 결국 수작업 땜질로 돌아온다)
  B. 폐쇄식이 문헌 표를 재현하는가                    → closure.py
  C. 의도 스펙이 물리 문제로 번역되는가               → env_model.py
  D. 솔버가 결정적이고, 자연 자세 밴드 안의 해를 내는가 → balance.py
  E. **투명 의자 앉기(팔 뻗어 엉덩이만 뒤로) 꼼수를 막는가** → qc.py + natural_pose_priors.json
  F. 투영(오쏘 카메라) 오차 규칙                     → qc.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

import balance as BAL
import closure as CL
import env_model as EM
import qc as QC
import skeleton as SK

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)


@pytest.fixture(scope="module")
def sk():
    return SK.load()


@pytest.fixture(scope="module")
def geom(sk):
    return BAL.LegGeometry(sk)


def spec_v2(variant="01B", heel_mm=0.0):
    """01 squat_heels 의도 스펙 — 각도는 하나도 없다(의도·환경·제약뿐)."""
    return dict(schema="pose_spec/v2", id=variant, exercise="squat", variant=variant[-1],
                subject=dict(mass_kg=75.0, height_m=1.72),
                env=dict(shoes=dict(heel_height_mm=heel_mm),
                         stance=dict(width_mm=300, leg_out_deg=12.0, foot_yaw_deg=8.0, shin_out_deg=0.0)),
                contact_anchors=dict(mode="forefoot" if heel_mm > 5 else "dual_foot"),
                task=dict(depth=dict(type="hip_below_knee_mm", value=45.0),
                          targets=dict(com_ap_offset_mm=0.0, com_tolerance_mm=30.0, min_margin_mm=10.0)),
                rom_constraint=dict(profile="general_adult", overrides=dict(ankle_df=34.0)))


@pytest.fixture(scope="module")
def prob_b(sk):
    return EM.resolve(spec_v2("01B", 0.0), skeleton=sk)


@pytest.fixture(scope="module")
def prob_a(sk):
    return EM.resolve(spec_v2("01A", 48.0), skeleton=sk)


@pytest.fixture(scope="module")
def solved_b(prob_b, sk):
    g, diag, spec = BAL.solve(prob_b, sk=sk)
    return g, diag, spec


@pytest.fixture(scope="module")
def solved_a(prob_a, sk):
    g, diag, spec = BAL.solve(prob_a, sk=sk)
    return g, diag, spec


# ---------------------------------------------------------------- A. 해석 골격
def test_skeleton_matches_rendered_mesh(sk):
    """**폐루프**: 같은 스펙을 렌더(Blender 메시)에서 돌린 관질 좌표와 해석 골격을 비교한다.

    이 테스트가 까지면 "솔버는 맞다는데 렌더는 다르다" 상태 — 모든 각도가 무의미해진다.
    (매니페스트가 없으면 건너뛰다 — 렌더 산출물은 저장소에 함께 넣지 않는다)
    """
    fc01 = os.path.join(os.path.dirname(SHARED), "fc01")
    man = os.path.join(fc01, "_manifest7.jsonl")
    specs_path = os.path.join(fc01, "specs_v7.json")
    if not (os.path.exists(man) and os.path.exists(specs_path)):
        pytest.skip("렌더 매니페스트/specs_v7.json 없음 — run_v7.sh 를 먼저 돌려야 함")
    specs = json.load(open(specs_path))
    recs = {}
    for line in open(man):
        r = json.loads(line)
        recs[(r["variant"], r["tag"])] = r
    keys = ("Hips", "Spine", "neck", "LeftUpLeg", "LeftLeg", "LeftFoot",
            "RightUpLeg", "RightLeg", "RightFoot", "LeftArm", "LeftForeArm", "LeftHand")
    worst = 0.0
    for v in ("01B", "01A"):
        r = recs.get((v, "side"))
        if not r:
            continue
        pos, D, _ = sk.fk(dict(specs[v]))
        gpos, _ = sk.ground(pos, D)
        for b in keys:
            if b not in r["joints"]:
                continue
            d = float(np.linalg.norm(gpos[b] - np.array(r["joints"][b])) * 1000.0)
            worst = max(worst, d)
            assert d < 12.0, (v, b, round(d, 1))
    assert worst < 12.0


def test_skeleton_com_is_whole_body(sk):
    pos, D, _ = sk.fk(dict(hip=60, shin=20, torso=20, arm_flex=30, elbow=10))
    c, segs, m = sk.com(pos, body_mass_kg=75.0)
    assert m == pytest.approx(75.0, abs=1e-6)
    assert abs(sum(w for w, _ in segs.values()) - 1.0) < 1e-9
    assert -1.0 < c[0] < 1.0 and 0.0 < c[2] < 1.2        # 몸 안 어딘가(mm 단위 아님, m)


def test_skeleton_leg_lengths_match_blend(sk):
    """skeleton.json 은 formcheck_rig_v5.blend 1회 실측 — 값이 바뀌면 렌더와 어긋난다."""
    L = sk.L
    assert L["thigh"] == pytest.approx(0.38861, abs=1e-4)
    seg = float(np.linalg.norm(sk.head["LeftLeg"] - sk.head["LeftUpLeg"]))
    assert seg == pytest.approx(sk.data["segments"]["Left_thigh"], abs=1e-3)   # 좌/우 평균(rep)과는 12.6mm 차
    assert "LeftToeBase" in sk.head and "LeftFoot" in sk.head


def test_support_polygon_dual_foot(geom, prob_b):
    """평발 스쿼트 지지면은 발 전체 — AP 폭이 발 길이(241mm) 수준이어야 한다."""
    g = geom.evaluate(prob_b, 88, 33, 40, 80, 8, 0)
    span = g["support_ap"][1] - g["support_ap"][0]
    assert 225.0 < span < 305.0, span
    assert g["patches"]["left_foot"].shape[0] >= 10          # 발바닥 전체가 접지(13점)


def test_support_polygon_forefoot_narrower(geom, prob_a, prob_b):
    """뒤꿈치가 들리면 지지면이 발볼로 줄어든다 — forefoot < dual_foot."""
    g_fore = geom.evaluate(prob_a, 92, 36, 30, 50, 14, 28.0)
    g_flat = geom.evaluate(prob_b, 92, 36, 30, 50, 14, 0.0)
    span_fore = g_fore["support_ap"][1] - g_fore["support_ap"][0]
    span_flat = g_flat["support_ap"][1] - g_flat["support_ap"][0]
    assert span_fore < span_flat


# ---------------------------------------------------------------- B. 폐쇄식
def test_closure_roundtrip():
    for a in (60, 80, 90, 100, 110):
        for b in (10, 25, 35, 45):
            d, h = CL.forward(a, b)
            out = CL.solve_leg(h, d)
            assert out["feasible"], (a, b, out)
            assert out["hip_deg"] == pytest.approx(a, abs=0.6), (a, b)
            assert out["shin_deg"] == pytest.approx(b, abs=0.6), (a, b)
            assert out["residual_mm"] < 1.0


def test_closure_reproduces_matrix_table():
    """env_biomechanics_matrix.json closure_tables.squat 행을 식으로 재현(±2°)."""
    m = json.load(open(os.path.join(SHARED, "env_biomechanics_matrix.json")))
    rows = CL.table_check(m["closure_tables"]["squat"]["rows"])
    assert rows
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad[:3]


def test_closure_df_demand_drops_with_sit_back():
    """같은 깊이에서 골반을 뒤로 빼면(sit back 큐) 배굴곡 요구가 줄어든다 — 수리안의 근거."""
    demands = [CL.solve_leg(0.26, d)["shin_deg"] for d in (0.10, 0.13, 0.16, 0.19)]
    assert demands == sorted(demands, reverse=True), demands
    assert demands[0] - demands[-1] > 10.0


def test_closure_repair_options_order_and_effect():
    """깊이를 지키면 배굴곡 43°(불가능), 수리안은 비용순 네 가지를 수치와 함께 낸다."""
    cur, opts = CL.repair_options(0.244, 0.106, df_available_deg=34.0)
    assert cur["shin_deg"] > 34.0
    kinds = [o["kind"] for o in opts]
    assert kinds == ["depth_up", "hip_back_more", "heel_lift", "stance_change"]
    for o in opts[:2]:
        assert o["result"]["shin_deg"] <= 34.0 + 0.6, o
        assert o["estimated"] is False
    assert opts[2]["estimated"] is True


# ---------------------------------------------------------------- C. env_model
def test_env_model_contact_mode_from_heel(prob_b, prob_a):
    assert prob_b["contact_mode"] == "dual_foot"
    assert prob_a["contact_mode"] == "forefoot"
    assert prob_a["heel_lift_mm"] == pytest.approx(48.0, abs=1e-6)


def test_env_model_depth_and_df(prob_b):
    assert prob_b["depth"]["hip_angle_deg"] == pytest.approx(96.8, abs=0.3)
    assert prob_b["df_available_deg"] == pytest.approx(34.0, abs=1e-6)
    # 깊이 목표(골반 높이)는 발목 위 높이로 환산돼 있어야 한다
    assert 0.25 < prob_b["depth"]["hip_height_m"] < 0.32


def test_env_model_priors_version(prob_b):
    pr = json.load(open(os.path.join(SHARED, "natural_pose_priors.json")))
    assert prob_b["priors_version"] == pr["version"]
    assert "chair_flat_guard" in prob_b["rules"]
    assert "arm_free_balance" in prob_b["rules"]


def test_bands_come_from_priors(prob_b):
    b = BAL._bands_from_rules(prob_b)
    pr = json.load(open(os.path.join(SHARED, "natural_pose_priors.json")))
    rules = pr["families"]["crouch_bilateral"]["rules"]
    assert b["knee"] == rules["knee_flexion_deg"]["ideal"]
    assert b["torso"] == rules["torso_incline_deg"]["ideal"]
    assert b["arm_flex"] == rules["arm_counterbalance"]["ideal_shoulder_flexion"]


# ---------------------------------------------------------------- D. 솔버
def test_solver_is_deterministic(prob_b, sk, solved_b):
    g1 = solved_b[0]
    g2, _, _ = BAL.solve(prob_b, sk=sk)
    assert g1["spec"]["hip"] == pytest.approx(g2["spec"]["hip"], abs=1e-9)
    assert g1["spec"]["torso"] == pytest.approx(g2["spec"]["torso"], abs=1e-9)


def test_solved_B_inside_natural_bands(solved_b, prob_b):
    g = solved_b[0]
    b = BAL._bands_from_rules(prob_b)
    assert g["hip_minus_knee_mm"] < -20.0                       # 골반이 무릎보다 확실히 낮다(딥스쿼트)
    assert b["hipback"][0] <= g["hip_back_mm"] <= b["hipback"][1]
    assert b["knee"][0] <= g["knee_flexion"] <= b["knee"][1]
    assert b["torso"][0] - 3.5 <= g["torso"] <= b["torso"][1]   # 측정 눈금(spec↔measure) 오프셋 허용
    assert b["arm_flex"][0] <= g["spec"]["arm_flex"] <= b["arm_flex"][1]
    assert g["margin_mm"] > 10.0


def test_solved_heel_variant_keeps_balance(solved_a):
    g = solved_a[0]
    assert g["margin_mm"] > 10.0
    assert g["hip_minus_knee_mm"] < 0.0
    assert g["spec"]["ankle"] > 10.0                            # 뒤꿈치가 들린 만큼 발 pitch


def test_solver_does_not_produce_v6_pose(solved_b):
    """v6 반려 자세의 지문(넙다리 수평 · 어깨굴곡 80)이 해에 남아 있으면 안 된다."""
    g = solved_b[0]
    assert not (abs(g["hip"] - 88.0) < 1.5 and g["spec"]["arm_flex"] > 70.0)
    assert g["hip"] > 93.0, g["hip"]
    assert g["spec"]["arm_flex"] < 65.0


# ---------------------------------------------------------------- E. 투명 의자 가드
def _verdict(geom, prob, args):
    g = geom.evaluate(prob, *args)
    return g, QC.evaluate(prob, g, cam=dict(yaw=8.0, pitch=5.0))


def test_qc_blocks_v6_transparent_chair(geom, prob_b):
    """01 v6 실측 그대로(hip 88 · shin 33 · torso 40 · 팔 80/8) → FAIL 이어야 한다."""
    g, r = _verdict(geom, prob_b, (88, 33, 40, 80, 8, 0))
    assert r["verdict"] == QC.FAIL
    names = " ".join(r["fails"])
    assert "의자 앉기 복합 가드" in names or "어깨 굴곡" in names
    assert abs(g["com_ap_mm"] - g["ref_ap"]) < 40.0             # CoM 은 지지면 안이었다(!) — 그래서 prior 가 필요


def test_qc_blocks_chair_even_when_arms_in_band(geom, prob_b):
    """팔을 밴드 안(55°)으로 낮춰도 '골반=무릎 높이 + 엉덩이 뒤로'면 FAIL."""
    g, r = _verdict(geom, prob_b, (88, 30, 32, 55, 14, 0))
    assert r["verdict"] == QC.FAIL
    assert any("의자 앉기 복합 가드" in f for f in r["fails"])
    assert g["hip_minus_knee_mm"] > -20.0 and g["hip_back_mm"] > 145.0


def test_qc_blocks_straight_arm_reach(geom, prob_b):
    """어깨굴곡 80 + 팔꿈치 편 상태(직선 뻗기)는 그 자체로 FAIL."""
    g, r = _verdict(geom, prob_b, (97, 34, 30, 80, 6, 0))
    assert r["verdict"] == QC.FAIL
    assert any("어깨 굴곡" in f for f in r["fails"])


def test_qc_passes_solved_v7_B(geom, prob_b, solved_b):
    g, r = _verdict(geom, prob_b, (solved_b[0]["hip"], solved_b[0]["shin"], solved_b[0]["torso"],
                                   solved_b[0]["spec"]["arm_flex"], solved_b[0]["spec"]["elbow"],
                                   solved_b[0]["spec"]["ankle"]))
    assert r["verdict"] != QC.FAIL, r["fails"]
    assert r["metrics"]["arm_free_margin_mm"] >= 0.0


def test_qc_passes_solved_v7_A(geom, prob_a, solved_a):
    g, r = _verdict(geom, prob_a, (solved_a[0]["hip"], solved_a[0]["shin"], solved_a[0]["torso"],
                                   solved_a[0]["spec"]["arm_flex"], solved_a[0]["spec"]["elbow"],
                                   solved_a[0]["spec"]["ankle"]))
    assert r["verdict"] != QC.FAIL, r["fails"]
    # 모델의 forefoot 접지면은 메시보다 보수적이다(발끝 쪽만 접지로 잡혀 지지면이 좁다).
    # 여기서는 FAIL 문턱(-25mm)을 넘지 않는 것만 확인하고, 메시 실측값은 아래 폐루프 테스트가 본다.
    assert r["metrics"]["arm_free_margin_mm"] > -25.0


def test_arm_free_margin_detects_arm_dependence(geom, prob_b):
    """같은 다리 각도에서 팔을 더 뻗으면 CoM 은 앞으로 가지만, 팔을 빼면 뒤로 돌아간다."""
    g_arm = geom.evaluate(prob_b, 88, 33, 40, 80, 8, 0)
    g_low = geom.evaluate(prob_b, 88, 33, 40, 10, 8, 0)
    f_arm = QC.arm_free_com(g_arm["support"], QC._body_com_block(g_arm, None))
    f_low = QC.arm_free_com(g_low["support"], QC._body_com_block(g_low, None))
    assert f_arm is not None and f_low is not None
    assert g_arm["com_ap_mm"] > g_low["com_ap_mm"]                 # 팔을 뻗으면 CoM 이 앞으로
    assert f_arm["margin_mm"] < f_low["margin_mm"] + 1e-6           # 팔을 뺀 몸은 오히려 뒤


# ---------------------------------------------------------------- F. 투영
def test_mesh_arm_free_balance_both_variants():
    """렌더 전 QC(_qc7.jsonl)의 메시 기준 무팔 CoM 여유 — A/B 둘 다 팔을 빼고도 서 있어야 한다."""
    p = os.path.join(os.path.dirname(SHARED), "fc01", "_qc7.jsonl")
    if not os.path.exists(p):
        pytest.skip("_qc7.jsonl 없음 — solve_01.py --probe 를 먼저 돌려야 함")
    seen = {}
    for line in open(p):
        r = json.loads(line)
        seen[r["variant"]] = r
    for v in ("01A", "01B"):
        r = seen.get(v)
        if not r:
            continue
        assert r["verdict"] == QC.PASS, (v, r["fails"], r["warnings"])
        assert r["qc"]["arm_free_margin_mm"] > 0.0, (v, r["qc"]["arm_free_margin_mm"])
        assert r["qc"]["hip_minus_knee_mm"] < -20.0, (v, r["qc"]["hip_minus_knee_mm"])


def test_projection_is_identity_at_yaw0():
    for ang in (20.0, 40.0, 60.0):
        assert QC.proj_error(ang, 0.0, 5.0) == pytest.approx(ang, abs=0.15)


def test_projection_error_small_inside_10deg_yaw():
    for ang in (26.0, 34.0):
        assert abs(QC.proj_error(ang, 10.0, 5.0) - ang) < 3.0
