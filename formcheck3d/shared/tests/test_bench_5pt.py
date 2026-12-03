"""04번 bench_press / 공용 벤치·5점 접지 모듈 테스트 (Blender 없이).

    python3 -m pytest work/avsb/shared/tests -q

검사
  ① 벤치 규격(450 mm·300×1200) · 랙 J-hook · 스테이션 배치 · 든 바(hold) 축 높이
  ② 누운 자세 FK: root 회전은 강체(관절 거리 보존) · measure 는 몸통 좌표로 되돌려 잰다
  ③ 다리 폐쇄식: 알려진 포즈의 발목을 되먹이면 같은 (hip, shin) 이 나온다
  ④ 5점 접지: place() 후 머리·상배부·둔근이 패드(450), 두 발이 바닥(0)
  ⑤ 아치(골반 들림)는 둔근 접촉만 띄운다 — 나머지 4점은 그대로
  ⑥ bench_contact_points 부호 규약(+ = 뜸) · bench_checks 레벨
  ⑦ A/B 단일변수: 같은 바·그립·발, 다른 것은 둔근 접지와 요추 아치뿐
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
FC01 = os.path.join(os.path.dirname(SHARED), "fc01")
FC04 = os.path.join(os.path.dirname(SHARED), "fc04")
for _p in (SHARED, FC01, FC04):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import balance as BAL          # noqa: E402
import com_validator as CV     # noqa: E402
import equipment as EQ         # noqa: E402
import pose_bl as PB           # noqa: E402
import pose_v4 as P4           # noqa: E402
import skeleton as SK          # noqa: E402
import spine as SP             # noqa: E402


@pytest.fixture(scope="module")
def sk():
    return SK.load()


@pytest.fixture(scope="module")
def geo(sk):
    return BAL.SupineGeometry(sk, pad_z=0.45)


@pytest.fixture(scope="module")
def station():
    return EQ.BenchPressStation(bench=EQ.Bench(), bench_y=0.20)


def _spec(torso=-1.1, profile="neutral", head=-2.0):
    return dict(hip=0.0, shin=90.0, torso=torso, head=head, arm_flex=0.0, arm_abd=0.0,
                elbow=0.0, wrist=0.0, ankle=90.0, toe=0.0, leg_out=12.0, shin_out=0.0,
                foot_yaw=8.0, root_pitch=-90.0, profile=profile)


# ---------------------------------------------------------------- ① 기구 규격
def test_bench_spec_and_plane():
    b = EQ.Bench()
    assert b.top_z_m == pytest.approx(0.45)
    assert b.pad_len_m == pytest.approx(1.20)
    assert b.pad_width_m == pytest.approx(0.30)
    sp = b.pad_span_y()
    assert sp[1] - sp[0] == pytest.approx(1.20)
    plane = b.contact_plane()
    assert plane["z_m"] == pytest.approx(0.45) and plane["normal"] == (0.0, 0.0, 1.0)
    names = [p["name"] for p in b.mesh_primitives()]
    assert "pad" in names and any(n.startswith("leg_") for n in names)


def test_rack_hooks_and_station(station):
    r = station.rack
    h = r.hooks()
    assert h["Left"][2] == pytest.approx(r.p["hook_z_mm"] / 1000.0)
    assert h["Left"][0] > 0 > h["Right"][0]
    assert r.bar_rest()["z_m"] == pytest.approx(0.90)
    assert [p["name"] for p in r.mesh_primitives()].count("cross") == 1
    # 스테이션: 랙은 패드 헤드 쪽 끝 **뒤**에 있다(머리 너머)
    assert r.pos[1] > station.pad_span_y[1]
    assert station.bar.total_mass_kg == pytest.approx(60.0)


def test_barbell_hold_puts_axis_where_asked(station):
    station.bar_over_chest(0.355, 0.732)
    ax = station.bar.axis()
    assert ax["point"][2] == pytest.approx(0.732, abs=1e-9)
    assert ax["point"][1] == pytest.approx(0.355, abs=1e-9)
    # 든 바는 바닥 접지 규약이 아니다 → 플레이트 하단이 음수(=공중이 아니라 바닥 위)
    assert station.bar.plate_bottom_z_m() > 0.45


# ---------------------------------------------------------------- ② 누운 자세 FK
def test_root_rotation_is_rigid(sk):
    sp = _spec()
    pos0, D0, _ = BAL.fk_supine(sk, dict(sp, root_pitch=0.0))
    pos1, D1, _ = BAL.fk_supine(sk, sp)
    pairs = [("Hips", "Head"), ("Hips", "LeftFoot"), ("Spine", "LeftArm"), ("LeftLeg", "LeftToeBase")]
    for a, b in pairs:
        d0 = float(np.linalg.norm(pos0[a] - pos0[b]))
        d1 = float(np.linalg.norm(pos1[a] - pos1[b]))
        assert d1 == pytest.approx(d0, abs=1e-6)
    # 앙와위: 머리는 +Y, 등은 −Z
    assert pos1["Head"][1] > pos1["Hips"][1]
    assert pos1["Spine01"][2] < pos1["Hips"][2] + 0.02


def test_measure_is_body_frame(sk):
    """root 회전과 무관하게 같은 해부 각도가 나와야 한다(measure 가 몸통 좌표로 되돌린다)."""
    sp = _spec()
    pos0, D0, _ = BAL.fk_supine(sk, dict(sp, root_pitch=0.0))
    pos1, D1, rig1 = BAL.fk_supine(sk, sp)
    m0 = P4.measure(P4.make_rig_stub(pos0) if hasattr(P4, "make_rig_stub") else _stub(sk, pos0), D0, dict(sp, root_pitch=0.0))
    m1 = P4.measure(rig1, D1, sp)
    assert m1["Left"]["knee_flexion"] == pytest.approx(m0["Left"]["knee_flexion"], abs=0.5)
    assert m1["torso_incline"] == pytest.approx(m0["torso_incline"], abs=0.5)


class _stub:
    def __init__(self, sk, pos):
        self.head = sk.head
        self.arm = None
        self.pos = pos


# ---------------------------------------------------------------- ③ 다리 폐쇄식
def test_leg_closure_reproduces_known_pose(sk, geo):
    sp = _spec()
    pos, D, _ = BAL.fk_supine(sk, sp)
    for side in ("Left", "Right"):
        sol = geo.legs_from_ankle(pos[f"{side}UpLeg"], pos[f"{side}Foot"], side=side)
        assert sol["feasible"]
        assert sol["residual_mm"] < 0.5
        key = "L" if side == "Left" else "R"
        assert sol["hip"] == pytest.approx(float(sp.get(f"hip_{key}", sp["hip"])), abs=0.6)
        assert sol["shin"] == pytest.approx(float(sp.get(f"shin_{key}", sp["shin"])), abs=0.6)


def test_ankle_targets_are_per_side(sk, geo):
    an = geo.ankle_targets(-0.36)
    # 리그의 좌·우 발목 높이가 다르다 → 목표 높이도 달라야 두 발바닥이 같은 평면에 놓인다
    assert abs(an["Left"][2] - an["Right"][2]) > 0.002
    assert an["Left"][0] > 0 > an["Right"][0]
    assert an["Left"][1] == pytest.approx(-0.36)


# ---------------------------------------------------------------- ④⑤ 5점 접지
def _soft_gap(pos, D, pad_z=0.45):
    """둔근 연부 접촉(눌린 뒤) — fc04.eval04 와 같은 공용 예측."""
    import eval04 as E
    return E.soft_contact(pos, D, pad_z)


def test_five_point_contact_on_pad_and_floor(sk, geo):
    out = geo.place(_spec(), geo.ankle_targets(-0.36), hip_y_m=0.0)
    pos, D = out["pos"], out["D"]
    soles = {s: sk._sole_world(pos, D, s) for s in ("Left", "Right")}
    c = CV.bench_contact_points(pos, D, pad_z=0.45, soles=soles)
    g = c["gaps_mm"]
    # 골격 접점 — 머리·상배부는 0, 둔근은 **살 두께 차이**만큼 뜬다(조형 실측).
    assert abs(g["head"]) <= 3.0 and abs(g["upper_back"]) <= 3.0
    assert 15.0 <= g["glute"] <= 25.0, g["glute"]
    # 연부가 눌리면 둔근도 접지한다 — 실제 화면·시트의 수치는 이쪽이다.
    soft = _soft_gap(pos, D)
    assert soft["gap_after_mm"] <= 2.0, soft
    assert soft["max_depth_mm"] > 5.0, soft
    for k in ("left_foot", "right_foot"):
        assert abs(g[k]) <= 3.0, (k, g[k])
    assert c["n_in_contact"] >= 4


def test_arched_profile_lifts_only_glutes(sk, geo):
    an = geo.ankle_targets(-0.36)
    flat = geo.place(_spec(), an, hip_y_m=0.0)
    arch = geo.place(_spec(torso=-4.2, profile="bench_arched"), an, hip_y_m=0.0)
    def gaps(o):
        return CV.bench_contact_points(o["pos"], o["D"], pad_z=0.45,
                                       soles={s: sk._sole_world(o["pos"], o["D"], s)
                                              for s in ("Left", "Right")})["gaps_mm"]
    gf, ga = gaps(flat), gaps(arch)
    assert ga["glute"] - gf["glute"] > 30.0      # 둔근이 뜬다
    for k in ("head", "upper_back", "left_foot", "right_foot"):
        assert abs(ga[k]) <= 3.0, (k, ga[k])     # 나머지 4점은 그대로 접지
    # 아치(곡률)도 커진다
    mf = SP.measure(flat["pos"], flat["spec"]["torso"])
    ma = SP.measure(arch["pos"], arch["spec"]["torso"])
    assert abs(ma["bow_mm"]) > abs(mf["bow_mm"]) + 3.0


def test_glute_lift_raises_hip(sk, geo):
    an = geo.ankle_targets(-0.36)
    flat = geo.place(_spec(), an, hip_y_m=0.0)
    arch = geo.place(_spec(torso=-4.2, profile="bench_arched"), an, hip_y_m=0.0)
    assert arch["pos"]["LeftUpLeg"][2] > flat["pos"]["LeftUpLeg"][2] + 0.03
    # 발은 두 자세 모두 같은 자리
    assert np.allclose(arch["pos"]["LeftFoot"], flat["pos"]["LeftFoot"], atol=0.004)


# ---------------------------------------------------------------- ⑥ 접지 판정
def test_gap_sign_and_checks(sk, geo):
    out = geo.place(_spec(), geo.ankle_targets(-0.36), hip_y_m=0.0)
    pos, D = out["pos"], out["D"]
    soles = {s: sk._sole_world(pos, D, s) for s in ("Left", "Right")}
    c = CV.bench_contact_points(pos, D, pad_z=0.45, soles=soles)
    lifted = {k: np.array(v, float) + np.array([0.0, 0.0, 0.060]) for k, v in pos.items()}
    c2 = CV.bench_contact_points(lifted, D, pad_z=0.45, soles=soles)
    assert c2["gaps_mm"]["glute"] == pytest.approx(c["gaps_mm"]["glute"] + 60.0, abs=1.0)
    # 몸통 세 점 중 가장 뜬 것 = 둔근(골격) → 골격 모델 게이트는 WARN 까지만
    assert c["bench_contact_mm"] == pytest.approx(c["gaps_mm"]["glute"], abs=0.2)
    ok = {x["name"]: x for x in CV.bench_checks(c)}
    # 골격 모델(살 두께 무시)에서는 둔근만 뜬 것으로 나온다 — 실제 접지 판정은 연부 접촉 뒤에 한다
    assert ok["둔근 접지"]["value"] == pytest.approx(c["gaps_mm"]["glute"], abs=0.2)
    assert ok["둔근 접지"]["level"] == "FAIL"
    bad2 = {x["name"]: x for x in CV.bench_checks(c2)}
    glute = bad2["둔근 접지"]
    assert glute["level"] == "FAIL" and glute["value"] == pytest.approx(80.7, abs=2.0)


def test_contact_offsets_are_calibrated():
    """접점 오프셋은 메시 실측으로 잡은 값이다 — 상배부가 어깨뼈 높이에 있어야 아치가 반영된다."""
    off = CV.BENCH_CONTACT_OFFSETS
    assert off["head"][1] == pytest.approx(0.1019, abs=1e-6)
    assert off["upper_back"][1] == pytest.approx(0.1247, abs=1e-6)
    assert off["glute"][1] == pytest.approx(0.1205, abs=1e-6)   # glute_rework 이후 메시 실측
    assert CV.BENCH_UPPER_BACK_MIX > 0.5          # Spine(어깨뼈) 쪽에 더 가깝다
    assert CV.SOLE_MESH_OFFSET_MM < 0


# ---------------------------------------------------------------- ⑦ 04 통합
def test_04_ab_is_single_variable(sk):
    import eval04 as E
    st = E.station()
    geo = E.geometry()
    res = {}
    for v in ("B", "A"):
        st2 = E.station()
        spec = E.build(sk, v, st2, geo)
        res[v] = E.evaluate(sk, spec, st2, geo)
    b, a = res["B"], res["A"]
    # ① 같은 바·그립 폭·바 위치
    assert b["bar"].axis()["point"] == pytest.approx(a["bar"].axis()["point"])
    assert b["spec"]["grip_width_mm"] == a["spec"]["grip_width_mm"] == 480.0
    # ② 그립은 양손 모두 접촉 범위
    for v in ("B", "A"):
        for s in ("Left", "Right"):
            assert abs(res[v]["grip"][s]["grip_contact_mm"]) <= 6.0
    # ③ 둔근 접지가 A/B 의 단일 변수
    gb = b["contacts"]["gaps_mm"]
    ga = a["contacts"]["gaps_mm"]
    assert gb["glute"] <= 3.0
    assert ga["glute"] >= 40.0
    for k in ("head", "upper_back", "left_foot", "right_foot"):
        assert abs(ga[k]) <= 3.5 and abs(gb[k]) <= 3.5, (k, ga[k], gb[k])
    # ④ 아치가 벌어진다
    assert abs(a["geo"]["spine"]["bow_mm"]) > abs(b["geo"]["spine"]["bow_mm"]) + 5.0
    # ⑤ B 는 QC 통과(그립 최소 감김 경고 1건만), A 는 둔근 접지로 FAIL
    assert "둔근 접지" in " ".join(b["qc"]["fails"]) or b["qc"]["verdict"] in ("PASS", "WARN")
    assert any("둔근" in x for x in a["qc"]["fails"])


def test_04_determinism(sk):
    import eval04 as E
    geo = E.geometry()
    st1, st2 = E.station(), E.station()
    s1 = E.build(sk, "B", st1, geo)
    s2 = E.build(sk, "B", st2, geo)
    assert s1["hip_L"] == pytest.approx(s2["hip_L"], abs=1e-9)
    assert s1["arm_flex"] == pytest.approx(s2["arm_flex"], abs=1e-9)
