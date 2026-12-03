"""glute_squash 규칙 테스트 — Blender 없이 도는 부분만.

굴곡 연동 압착 보정의 '약속'을 고정한다:
  · 선 자세(굴곡 0) 항등, START 이하 0, FULL 이상 1
  · 드라이버 식은 UpLeg ROT_W 하나만 쓰는 simple expression
  · 웨이트 프로파일은 볼기주름 구간에서 0.9 이상을 유지
  · 정렬 파라미터는 '정점만 조금' 옮기는 범위
"""
import math

import pytest

import glute_squash as GS


def test_squash_factor_endpoints_and_monotonic():
    assert GS.squash_factor(0.0) == 0.0
    assert GS.squash_factor(GS.START_DEG) == 0.0
    assert GS.squash_factor(GS.FULL_DEG) == 1.0
    assert GS.squash_factor(134.0) == 1.0          # FULL 이상은 포화
    vals = [GS.squash_factor(a) for a in range(0, 141, 5)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


def test_squash_factor_rejects_bad_range():
    with pytest.raises(ValueError):
        GS.squash_factor(90.0, start=140.0, full=100.0)


def test_driver_expression_shape():
    spec = GS.driver_expression("Left")
    assert spec["variable"] == "qL"
    assert spec["target_bone"] == "LeftUpLeg"
    for key in ("scale_y", "location_y"):
        e = spec[key]
        assert "qL" in e
        assert "acos" in e
        assert "lambda" not in e and "import" not in e   # simple expression 만
    # 굴곡 0(θ=0 → q=1)에서 scale 이 정확히 1.0 로 계산되는지 (식 그대로 평가)
    def ev(expr, q):
        f = eval(expr, {"acos": math.acos, "min": min, "max": max}, {"qL": q})
        return f
    assert abs(ev("1.0*(1.0)", 1.0) - 1.0) < 1e-9
    assert abs(ev(spec["scale_y"], 1.0) - 1.0) < 1e-9              # 선 자세 = 항등
    q134 = math.cos(math.radians(134.0) / 2.0)
    assert abs(ev(spec["scale_y"], q134) - (1.0 - GS.SQUASH)) < 1e-3
    assert abs(ev(spec["scale_y"], 0.99))  <= 1.0


def test_weight_profile_rules():
    assert GS.weights_ok()
    assert GS.weight_at_z(90.0) >= 0.9
    assert GS.weight_at_z(70.0) == pytest.approx(GS.PROFILE[0][1])   # 구간 밖 = 끝값
    assert GS.weight_at_z(200.0) == pytest.approx(GS.PROFILE[-1][1])
    bad = [(82.0, 0.5), (80.0, 0.7)]                                  # z 역순
    assert not GS.weights_ok(bad)


def test_zone_covers_glute_but_not_back_or_thigh():
    z_lo, z_hi, y_min, x_max = GS.ZONE
    assert z_lo <= 84 and z_hi >= 104        # 볼기주름~천장골능
    assert y_min >= 0.0                      # 앞면(복부) 제외
    assert 18 <= x_max <= 24                 # 옆구리·팔 제외
    assert GS.FEATHER > 0


def test_align_limits():
    a = GS.ALIGN
    assert 0.1 <= a["clamp_cm"] <= 0.8        # 정점을 크게 옮기지 않는다
    assert 0.0 <= a["local"] <= 1.0
    assert a["r_max"] > 0 and a["pct"] >= 50


def test_bone_names_are_separate_from_anatomy():
    assert GS.BONE_PREFIX.endswith("_")
    for side in ("L", "R"):
        assert f"{GS.BONE_PREFIX}{side}" not in {
            "Hips", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "Spine02"}


# ---------------------------------------------------------------- v3: 시상면 굴곡 드라이버
def _q(deg_x=0.0, deg_z=0.0, deg_y=0.0):
    """로컬 축 회전 합성 쿼터니언 (w, x, y, z). 이 리그의 굴곡은 x 음수."""
    import numpy as np
    def q(axis, d):
        h = math.radians(d) / 2.0
        v = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[axis]
        return np.array([math.cos(h), *(math.sin(h) * v)])
    def mul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                         w1*x2 + x1*w2 + y1*z2 - z1*y2,
                         w1*y2 - x1*z2 + y1*w2 + z1*x2,
                         w1*z2 + x1*y2 - y1*x2 + z1*w2])
    return mul(mul(q("z", deg_z), q("x", deg_x)), q("y", deg_y))


def test_sagittal_pitch_pure_flexion():
    for a in (0.0, 30.0, 90.0, 122.0, 152.0):
        q = _q(deg_x=-a)                       # 리그 규약: 굴곡 = 로컬 X 음수
        assert GS.sagittal_pitch(*q) == pytest.approx(a, abs=0.2)


def test_sagittal_pitch_ignores_abduction_and_twist():
    q0 = _q(deg_x=-100.0)
    base = GS.sagittal_pitch(*q0)
    for abd in (5.0, 12.0, 20.0):
        q = _q(deg_x=-100.0, deg_z=-abd)
        assert abs(GS.sagittal_pitch(*q) - base) < 4.0      # 외전 20° 에서도 4° 이내
    for tw in (10.0, 25.0):
        q = _q(deg_x=-100.0, deg_y=tw)
        assert abs(GS.sagittal_pitch(*q) - base) < 1.0      # 축 회전은 시상면 성분을 안 바꾼다


def test_sagittal_pitch_sign_extension_negative():
    q = _q(deg_x=20.0)                          # 신전(반대 방향)
    assert GS.sagittal_pitch(*q) < -5.0
    assert GS.squash_factor(max(0.0, GS.sagittal_pitch(*q))) == 0.0


def test_pitch_expression_is_simple_and_matches_model():
    e = GS.pitch_expression()
    for k in ("scale_y", "factor", "pitch"):
        s = e[k]
        assert "lambda" not in s and "import" not in s and "__" not in s
    # 식 그대로 평가 — 순수 함수와 같은 값이어야 한다 (Blender simple expression 호환)
    def ev(expr, q):
        env = {"atan2": math.atan2, "min": min, "max": max,
               "qW": q[0], "qX": q[1], "qY": q[2], "qZ": q[3]}
        return eval(expr, {"__builtins__": {}}, env)
    for a in (0.0, 45.0, 100.0, 152.0):
        q = _q(deg_x=-a)
        assert ev(e["pitch"], q) == pytest.approx(GS.sagittal_pitch(*q), abs=1e-6)
        want = 1.0 - GS.SQUASH * GS.squash_factor(a)
        assert ev(e["scale_y"], q) == pytest.approx(want, abs=1e-6)


def test_pitch_driver_vars_are_four_local_channels():
    assert GS.VARIANTS == ("qW", "qX", "qY", "qZ")
    assert [GS.CHANNELS[k][0] for k in GS.VARIANTS] == ["ROT_W", "ROT_X", "ROT_Y", "ROT_Z"]
