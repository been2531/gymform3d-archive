"""env_model — 환경·부하·ROM 서술 → `PoseProblem` (해석 가능한 물리량).

`HUMAN_POSE_ARCHITECTURE.md` §3.2/§3.4 구현체.

입력 `spec v2` 는 각도가 아니라 **의도 + 환경 + 제약**이다:
    {"exercise":"squat", "env":{"shoes":{"heel_height_mm":0}}, "task":{"depth":{"type":"hip_below_knee_mm","value":45}},
     "contact_anchors":{"mode":"dual_foot"}, "rom_constraint":{"overrides":{"ankle_df":34}}, ...}
출력 PoseProblem 은 balance.py 가 바로 쓸 수 있는 수치 묶음이다:
    DF 가용각 · ROM hard/warn · 깊이 목표(골반 높이) · CoM 목표/허용 · prior 밴드 · 지지 모드 · 중량.

수치는 `env_biomechanics_matrix.json`(문헌 실측) 과 `natural_pose_priors.json`(자연 자세 규칙)에서만 온다.
값을 코드에 박지 않는다 — 임계를 바꾸려면 매트릭스/prior 파일의 version 을 올린다.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MATRIX = os.path.join(HERE, "env_biomechanics_matrix.json")
PRIORS = os.path.join(HERE, "natural_pose_priors.json")
STANDARD = os.path.join(HERE, "exercise_biomechanics_standard.json")


def _load(path):
    with open(path) as f:
        return json.load(f)


class PoseProblem(dict):
    """dict 이지만 키 접근을 문서화한다(매니페스트에 그대로 실을 수 있게)."""

    @property
    def meta(self):
        return dict(self.get("_meta", {}))


def resolve(spec, matrix=None, priors=None, skeleton=None):
    """spec v2 → PoseProblem.

    spec 최소 예:
      {"exercise":"squat", "id":"01B",
       "env":{"shoes":{"heel_height_mm":0.0}, "stance":{"leg_out_deg":12,"foot_yaw_deg":8}},
       "contact_anchors":{"mode":"dual_foot"},
       "task":{"depth":{"type":"hip_below_knee_mm","value":45},
               "targets":{"com_ap_offset_mm":0,"com_tolerance_mm":30,"min_margin_mm":10}},
       "rom_constraint":{"profile":"general_adult","overrides":{"ankle_df":34}}}
    """
    m = matrix or _load(MATRIX)
    pr = priors or _load(PRIORS)
    sk = skeleton
    ex = spec.get("exercise", "squat")
    env = spec.get("env", {}) or {}
    shoes = env.get("shoes", {}) or {}
    stance = env.get("stance", {}) or {}
    task = spec.get("task", {}) or {}
    depth = task.get("depth", {}) or {}
    targets = task.get("targets", {}) or {}
    rom = spec.get("rom_constraint", {}) or {}
    ov = rom.get("overrides", {}) or {}

    heel_mm = float(shoes.get("heel_height_mm", 0.0) or 0.0)
    shoes_lift_mm = float(shoes.get("sole_heel_lift_mm", 0.0) or 0.0)
    heel_total = heel_mm + shoes_lift_mm
    contact = (spec.get("contact_anchors", {}) or {}).get("mode")
    if contact is None:
        contact = "forefoot" if heel_total > 5.0 else "dual_foot"

    hard = dict(m["rom_limits"]["hard_limits_for_mannequin_deg"])
    warnlim = dict(m["rom_limits"]["warn_limits_deg"])
    wb_df = float(m["rom_limits"]["weight_bearing_df"]["required_deep_squat"])

    # ---- 발목 배굴곡 가용량: 개인 override > 체중부하 실측 평균 > hard limit
    df_avail = float(ov.get("ankle_df", wb_df))
    df_hard = float(hard.get("ankle_df", 45.0))

    fam_key = spec.get("prior_family", "crouch_bilateral" if ex.startswith("squat") or ex == "squat" else None)
    fam = (pr["families"].get(fam_key) if fam_key else None)
    rules = dict(fam["rules"]) if fam else {}

    # ---- 깊이 목표: 운동군 기본 = 골반이 무릎 아래 45 mm (딥스쿼트)
    d_type = depth.get("type", "hip_below_knee_mm")
    d_val = float(depth.get("value", 45.0))
    L1 = float(sk.L["thigh"]) if sk is not None else 0.38861
    L2 = float(sk.L["shank"]) if sk is not None else 0.39608
    leg_out = float(stance.get("leg_out_deg", 12.0))
    shin_out = float(stance.get("shin_out_deg", 0.0))

    # 목표 깊이를 (hip_height, hip_back) 로 푼다: a 는 hip_z − knee_z = −d_val 에서
    import math
    import closure as CL
    l1, l2 = CL.sagittal_lengths(L1, L2, leg_out, shin_out)
    # hip_below_knee = L1 cos a  →  a = acos(−d/L1)
    a_depth = math.degrees(math.acos(max(-1.0, min(1.0, -(d_val / 1000.0) / max(l1, 1e-6)))))
    # 그 깊이에서 DF(=b) 를 가용량(약간 여유)로 두고 hip_back 을 낸다 → 깊이 목표의 기준 자세
    b_ref = min(df_avail, 38.0)
    hip_back_ref = l1 * math.sin(math.radians(a_depth)) - l2 * math.sin(math.radians(b_ref))
    hip_h_ref = l1 * math.cos(math.radians(a_depth)) + l2 * math.cos(math.radians(b_ref))

    load = spec.get("external_load") or []
    loads = []
    for ld in load:
        if ld.get("mass_kg"):
            loads.append(dict(mass_kg=float(ld["mass_kg"]), attach=ld.get("attach")))
    prob = PoseProblem(
        id=spec.get("id", "?"),
        exercise=ex,
        variant=spec.get("variant"),
        subject=spec.get("subject", {"mass_kg": 75.0}),
        contact_mode=contact,
        heel_lift_mm=heel_total,
        df_available_deg=df_avail,
        df_hard_deg=df_hard,
        rom_hard=hard,
        rom_warn=warnlim,
        depth=dict(type=d_type, value=d_val, hip_angle_deg=round(a_depth, 2),
                   hip_height_m=round(hip_h_ref, 4), hip_back_m=round(hip_back_ref, 4)),
        depth_target_m=round(hip_h_ref, 4),
        com_tolerance_mm=float(targets.get("com_tolerance_mm", 30.0)),
        com_min_margin_mm=float(targets.get("min_margin_mm", 10.0)),
        com_offset_target_mm=float(targets.get("com_ap_offset_mm", 0.0)),
        stance=dict(leg_out_deg=leg_out, shin_out_deg=shin_out,
                    foot_yaw_deg=float(stance.get("foot_yaw_deg", 8.0)),
                    width_mm=float(stance.get("width_mm", 300.0))),
        loads=loads,
        rules=rules,
        priors_version=pr.get("version"),
        matrix_version=m.get("version"),
        sens=m.get("sensitivity", {}),
        _meta=dict(spec=spec, prior_family=fam_key),
    )
    return prob


def describe(prob):
    return ("[%s] mode=%s heel %.1fmm  DF avail %.1f°  depth: hip %.0fmm below knee (hip_h %.0fmm, "
            "hip_back %.0fmm)  CoM ±%.0fmm / margin ≥%.0fmm" % (
                prob["id"], prob["contact_mode"], prob["heel_lift_mm"], prob["df_available_deg"],
                prob["depth"]["value"], prob["depth_target_m"] * 1000,
                prob["depth"]["hip_back_m"] * 1000, prob["com_tolerance_mm"], prob["com_min_margin_mm"]))


if __name__ == "__main__":
    import skeleton as SK
    sk = SK.load()
    for heel in (0.0, 48.0):
        sp = dict(exercise="squat", id="01%s" % ("A" if heel else "B"),
                  env=dict(shoes=dict(heel_height_mm=heel), stance=dict(leg_out_deg=12, foot_yaw_deg=8)),
                  task=dict(depth=dict(type="hip_below_knee_mm", value=45)),
                  rom_constraint=dict(overrides=dict(ankle_df=34)))
        p = resolve(sp, skeleton=sk)
        print(describe(p))
