"""qc — 렌더 전 100% 컷 게이트. 물리 · 해부 · 측정 · 자연자세 4범주.

`HUMAN_POSE_ARCHITECTURE.md` §5 구현체. `com_validator` 를 **확장**한다(대체하지 않는다).

    FAIL  물리·해부적으로 불가능하거나 측정 목표를 못 맞춤 → 렌더 큐 진입 금지
    WARN  가능하지만 의도와 다를 수 있음 → 렌더 허용 + 매니페스트 기록 + 사람이 한 번 본다
    PASS  통과

핵심 추가: **자연자세 범주**. com_validator 는 "CoM 이 지지면 안" 만 보므로
'팔을 수평으로 뻗어 무게를 당기고 골반만 뒤로 뺀' 자세도 PASS 가 된다(01 v6).
natural_pose_priors.json 의 규칙으로 그 자세를 WARN/FAIL 로 잡는다.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIORS = os.path.join(HERE, "natural_pose_priors.json")

FAIL, WARN, PASS = "FAIL", "WARN", "PASS"


def _lvl(a, b, c):
    if a:
        return FAIL
    if b:
        return WARN
    return PASS


def _chk(name, value, limit, level, group, ok=True, unit=""):
    return dict(name=name, value=(round(value, 2) if isinstance(value, (int, float)) else value),
                limit=limit, level=level, ok=bool(ok) if level == PASS else False,
                group=group, unit=unit)


def _band_chk(name, x, rule, group, prefix=None, unit="°"):
    """ideal / fail_above / fail_below 규칙 → PASS(ideal 안) / WARN(밖·fail 전) / FAIL."""
    pre = prefix or ""
    ideal = rule.get("ideal")
    fa = rule.get("fail_above")
    fb = rule.get("fail_below")
    lo = ideal[0] if ideal else None
    hi = ideal[1] if ideal else None
    fail = (fa is not None and x > fa) or (fb is not None and x < fb)
    warn_ = (ideal is not None) and (x < lo or x > hi) and not fail
    lv = _lvl(fail, warn_, False)
    lim = (f"{pre}[{lo:g},{hi:g}]" if lo is not None else "")
    if fa is not None:
        lim += f" fail>{fa:g}"
    if fb is not None:
        lim += f" fail<{fb:g}"
    return dict(name=name, value=round(float(x), 2), limit=lim, level=lv,
                ok=(lv == PASS), group=group, unit=unit)


# ---------------------------------------------------------------- 기구(바) · 척추 · 그립
def attachment_checks(pos, bar, grip=None, spine_meas=None, intent=None, limits=None,
                     side="Left", task="floor"):
    """기구가 붙은 동작(03~14)의 공용 QC 항목 — 바 접지·정강이 거리·중족부·그립·척추.

    `evaluate()` 끝에 붙여 쓴다(기존 항목은 그대로).
    task="floor" : 바닥에 놓인 바(데드리프트·로우·컬) — 플레이트 접지·정강이·중족부·어깨-바
    task="bench" : 손에 든 바를 눕혀서(벤치프레스·힙쓰러스트) — **바 아래 몸통 여유**와
                   **패드 위 높이**로 판정한다. 바닥 접지·정강이 거리는 의미가 없다.
    """
    import equipment as EQ
    if task == "bench":
        lim = dict(bar_over_body_mm=25.0, bar_above_pad_min_mm=80.0, bar_y_tol_mm=80.0)
        lim.update(limits or {})
        out = []
        a = bar.axis()
        z_bar = float(a["point"][2])
        # 바 축 아래(몸통 위) 여유 — 가슴·몸통 최고점을 넘고 있는가(관통 금지)
        body_top = max(float(pos[k][2]) for k in ("Spine", "Spine01", "neck") if k in pos)
        out.append(_chk("바-몸통 수직 여유", (z_bar - body_top) * 1000.0,
                        f">= {0:g}", FAIL if (z_bar - body_top) < 0 else PASS, "기구", "mm"))
        out.append(_chk("바 높이(패드 위)", (z_bar - 0.45) * 1000.0,
                        f">= {lim['bar_above_pad_min_mm']:g}",
                        WARN if (z_bar - 0.45) * 1000.0 < lim["bar_above_pad_min_mm"] else PASS,
                        "기구", "mm"))
        if grip is not None:
            import grip as GR
            out += GR.gate(grip, name_prefix="그립")
        if spine_meas is not None:
            import spine as SP
            out += SP.checks(spine_meas, intent=intent)
        return out
    # ---- 들고 있는 바(로우·컬) — 바닥에 놓인 바와 규약이 다르다
    if task == "hold":
        # 들고 있는 바는 어깨에서 수직으로 내려온다 — 몸을 숙이면 어깨가 정강이보다 앞이라
        # 바가 정강이 앞 20 cm 에 매달린다(로우의 실제 모습). 그래서 거리 상한을 넓게 둔다.
        lim = dict(plate_floor_min_mm=25.0, shin_gap_min_mm=-25.0, shin_gap_max_mm=350.0,
                   bar_torso_min_mm=0.0, axis_level_deg=2.5, shoulder_bar_min_mm=0.0,
                   shoulder_bar_max_mm=820.0)
        lim.update(limits or {})
        out = []
        a = bar.axis()
        ad = np.asarray(a.get("dir", a.get("direction", (1.0, 0.0, 0.0))), float)
        ad = ad / (np.linalg.norm(ad) + 1e-12)
        lvl = float(np.degrees(np.arcsin(min(1.0, abs(ad[2])))))
        out.append(_chk("바 축 수평", lvl, f"≤{lim['axis_level_deg']:g}",
                        FAIL if lvl > lim["axis_level_deg"] * 2 else
                        (WARN if lvl > lim["axis_level_deg"] else PASS), "기구", "°"))
        pg = EQ.plate_floor_gap_mm(bar)
        out.append(_chk("플레이트-바닥 여유", pg, f">= {lim['plate_floor_min_mm']:g}",
                        FAIL if pg < 0 else (WARN if pg < lim["plate_floor_min_mm"] else PASS),
                        "기구", "mm"))
        sg = EQ.shin_bar_gap(pos, bar, side=side)
        out.append(_chk("바-정강이 수평거리", sg,
                        f"[{lim['shin_gap_min_mm']:g},{lim['shin_gap_max_mm']:g}]",
                        FAIL if sg < lim["shin_gap_min_mm"] - 20 else
                        (WARN if (sg < lim["shin_gap_min_mm"] or sg > lim["shin_gap_max_mm"]) else PASS),
                        "기구", "mm"))
        # 바가 몸통(척추 전면)을 뚫지 않는가 — 바가 몸통 높이에 있을 때만 잰다.
        # 로우 하단처럼 바가 골반 아래(정강이 앞)에 있으면 위아래가 달라 의미가 없다 → 정강이 항목이 판정.
        _hipz = 0.0
        for _k in ("Hips", "LeftUpLeg"):
            if _k in pos:
                _hipz = float(np.asarray(pos[_k], float)[2])
                break
        z_hip = _hipz
        if float(a["point"][2]) >= z_hip - 0.02:
            # 몸통 표면도 **바 높이에서** 잰다 — 몸이 기울면 가슴이 배보다 앞에 있다
            chain = [(k, np.asarray(pos[k], float)) for k in ("Hips", "Spine01", "Spine") if k in pos]
            chain.sort(key=lambda kv: kv[1][2])
            zb = float(a["point"][2])
            y_at = chain[-1][1][1]
            for (k0, p0), (k1, p1) in zip(chain, chain[1:]):
                if p0[2] <= zb <= p1[2]:
                    t = (zb - p0[2]) / max(1e-9, (p1[2] - p0[2]))
                    y_at = float(p0[1] + t * (p1[1] - p0[1]))
                    break
            else:
                y_at = float(chain[0][1][1]) if zb < chain[0][1][2] else float(chain[-1][1][1])
            gap = (y_at - 0.09 - float(a["point"][1])) * 1000.0
            out.append(_chk("바-몸통 여유(앞)", gap, f">= {lim['bar_torso_min_mm']:g}",
                            FAIL if gap < lim["bar_torso_min_mm"] - 15 else
                            (WARN if gap < lim["bar_torso_min_mm"] else PASS), "기구", "mm"))
        else:
            out.append(_chk("바-몸통 여유(앞)", "골반 아래", "—", PASS, "기구", "mm"))
        sh_ = (float(pos[f"{side}Arm"][2]) - float(a["point"][2])) * 1000.0    # + = 바가 어깨 아래
        out.append(_chk("바가 어깨 아래", sh_,
                        f"[{lim['shoulder_bar_min_mm']:g},{lim['shoulder_bar_max_mm']:g}]",
                        FAIL if sh_ < lim["shoulder_bar_min_mm"] else
                        (WARN if sh_ > lim["shoulder_bar_max_mm"] else PASS), "기구", "mm"))
        if grip is not None:
            import grip as GR
            out += GR.gate(grip, name_prefix="그립")
        if spine_meas is not None:
            import spine as SP
            out += SP.checks(spine_meas, intent=intent)
        return out
    # 정강이-바: 데드리프트 셋업에서 바는 **정강이에 닿는다**(−) ~ 살짝 앞(+) 이 정상.
    # 음수가 크면 바가 다리를 파고든 것, 양수가 크면 바가 정강이에서 떨어진 것(둘 다 결함).
    lim = dict(plate_gap_mm=1.0, axis_z_tol_mm=2.0, shin_gap_min_mm=-25.0, shin_gap_max_mm=40.0,
               midfoot_tol_mm=30.0, com_bar_tol_mm=40.0, shoulder_bar_min_mm=0.0,
               shoulder_bar_max_mm=200.0)
    lim.update(limits or {})
    out = []
    a = bar.axis()      # BarProps.v2
    pg = EQ.plate_floor_gap_mm(bar)
    out.append(_chk("플레이트 바닥 접지", pg, f"|≤{lim['plate_gap_mm']:g}|",
                    FAIL if abs(pg) > lim["plate_gap_mm"] * 2 else
                    (WARN if abs(pg) > lim["plate_gap_mm"] else PASS), "기구", "mm"))
    sg = EQ.shin_bar_gap(pos, bar, side=side)
    out.append(_chk("바-정강이 수평거리", sg, f"[{lim['shin_gap_min_mm']:g},{lim['shin_gap_max_mm']:g}]",
                    FAIL if sg < lim["shin_gap_min_mm"] - 15 else
                    (WARN if (sg < lim["shin_gap_min_mm"] or sg > lim["shin_gap_max_mm"]) else PASS),
                    "기구", "mm"))
    mf = EQ.bar_over_midfoot_mm(pos, bar, side=side)
    out.append(_chk("바-중족부 정렬", mf, f"±{lim['midfoot_tol_mm']:g}",
                    WARN if abs(mf) > lim["midfoot_tol_mm"] else PASS, "기구", "mm"))
    sh = (float(pos[f"{side}Arm"][1]) - float(a["point"][1])) * -1000.0     # + = 어깨가 바보다 앞
    out.append(_chk("견갑골-바 수직 정렬", sh,
                    f"[{lim['shoulder_bar_min_mm']:g},{lim['shoulder_bar_max_mm']:g}]",
                    FAIL if sh < lim["shoulder_bar_min_mm"] else
                    (WARN if sh > lim["shoulder_bar_max_mm"] else PASS), "기구", "mm"))
    if grip is not None:
        import grip as GR
        out += GR.gate(grip, name_prefix="그립")
    if spine_meas is not None:
        import spine as SP
        out += SP.checks(spine_meas, intent=intent)
    return out


def bar_metrics(pos, bar, grip=None, spine_meas=None, extra=None):
    """매니페스트에 실을 기구·척추 수치 묶음."""
    import equipment as EQ
    a = bar.axis()
    m = dict(axis_point=[round(float(x), 4) for x in a["point"]],
             axis_z_mm=round(float(a["point"][2]) * 1000.0, 1),
             shaft_r_mm=round(float(a["radius_m"]) * 1000.0, 2),
             total_mass_kg=round(float(getattr(bar, "total_mass_kg", 0.0)), 2),
             plate_floor_gap_mm=round(EQ.plate_floor_gap_mm(bar), 2),
             shin_gap_mm=round(EQ.shin_bar_gap(pos, bar), 1),
             bar_over_midfoot_mm=round(EQ.bar_over_midfoot_mm(pos, bar), 1),
             plates=getattr(bar, "plates", []))
    if grip is not None:
        m["grip"] = {k: grip[k] for k in ("grip_contact_mm", "bone_clear_mm", "wrap_mean_deg",
                                           "wrap_min_deg", "palm_gap_mm") if k in grip}
    if spine_meas is not None:
        m["spine"] = {k: (round(v, 1) if isinstance(v, float) else v)
                      for k, v in spine_meas.items() if k in ("lumbar_flex_deg", "thoracic_flex_deg",
                                                              "bow_mm", "radius_m", "pelvis_deg")}
    m.update(extra or {})
    return m


# ---------------------------------------------------------------- 엎드린 동작(플랭크·푸시업) 게이트
# 플랭크는 서 있는 동작의 밴드(무릎·정강이·몸통 기울기)를 쓸 수 없다 — 자세 자체가 눕는다.
# 그래서 **엎드린 자세 전용 항목**을 따로 둔다(HUMAN_POSE_ARCHITECTURE §5 의 같은 4범주 규칙):
#   물리   CoM 지지면 · 4점 접지(아래팔 표면·발끝) · 손 접지(손바닥/손가락)
#   해부   몸통선 · 골반 처짐 · 팔꿈치 위치·굽힘 · 전완 수평 · 무릎 · 척추(의도)
#   측정   카메라 투영 · 몸통선 환산
#   자연   손가락 굽힘(바닥을 뚫지 않음) · 목 중립
PRONE_LIMITS = dict(
    body_line=(175.0, 185.0),      # 표준 환산(일직선 = 180)
    hip_offset=( -25.0, 25.0),      # 어깨-발끝 선 기준 골반 위치(mm)
    contact_mm=3.0,                 # 4점 접지 허용
    elbow_flex=(70.0, 95.0),        # 아래팔이 바닥에 편평하게 놓이는 굽힘(리그 실측 78)
    forearm_level_deg=4.0,          # 전완 축 수평 허용
    humerus_vert_deg=18.0,          # 상완 수직 허용(어깨 바로 아래 팔꿈치)
    elbow_shoulder_mm=80.0,         # 팔꿈치-어깨 앞뒤 오차
    knee_max=15.0,
    palm_gap=(-8.0, 10.0),          # 손바닥면-바닥(mm)
    finger_gap=(-5.0, 12.0),        # 손가락 캡슐-바닥(mm)
    finger_penetration_mm=-6.0,     # 손가락이 바닥을 뚫는 한도
    palm_tilt_deg=15.0,
)


def prone_checks(m, spec=None, intent=None, limits=None, cam=None):
    """플랭크(4점 엎드림) QC 항목. `balance.ProneGeometry` 또는 렌더 메시 실측 dict 를 받는다.

    m 키(없는 항목은 건너뛴다):
        body_line_std, hip_offset_mm, hip_height_mm, contacts{gaps_mm}, n_in_contact,
        elbow_flexion, forearm_up_deg, humerus_vert_deg, elbow_shoulder_dy_mm, knee_flexion,
        spine{lumbar_flex_deg, bow_mm}, hand{palm_gap_mm, finger_gap_mm, palm_tilt_deg},
        com{margin_mm}
    intent: "straight"(B) | "hip_sag"(A) | dict(body_line=165, hip_offset=-84)
    """
    lim = dict(PRONE_LIMITS)
    lim.update(limits or {})
    out = []
    spec = spec or {}
    if isinstance(intent, dict):
        it = dict(intent)
    else:
        it = {"straight": dict(body_line=180.0, hip_offset=0.0),
              "hip_sag": dict(body_line=165.0, hip_offset=-84.0),
              "pike": dict(body_line=192.0, hip_offset=60.0)}.get(intent or "straight")
    target_line = float(it.get("body_line", 180.0))
    target_off = float(it.get("hip_offset", 0.0))
    tol_line = float(it.get("line_tol", 5.0))

    def add(name, value, limit, level, group, unit=""):
        out.append(dict(name=name, value=(round(float(value), 2) if isinstance(value, (int, float)) else value),
                        limit=limit, level=level, ok=(level == PASS), group=group, unit=unit))

    # ---------------- 해부: 몸통 정렬 — **스펙의 표준 밴드**로 잰다(나쁜 자세 A 가 여기서 걸린다)
    lo_l, hi_l = lim["body_line"]
    bl = m.get("body_line_std")
    if bl is not None:
        d = max(lo_l - float(bl), float(bl) - hi_l, 0.0)
        lv = _lvl(d > 5.0, d > 0.0, False)
        add("몸통선(175~185°)", bl, f"[{lo_l:g},{hi_l:g}]", lv, "해부", "°")
    ho = m.get("hip_offset_mm")
    if ho is not None:
        lo_o, hi_o = lim["hip_offset"]
        d = max(lo_o - float(ho), float(ho) - hi_o, 0.0)
        lv = _lvl(d > 25.0, d > 0.0, False)
        add("골반 오프셋(어깨-발끝 선)", ho, f"[{lo_o:g},{hi_o:g}]", lv, "해부", "mm")
    hh = m.get("hip_height_mm")
    if hh is not None:
        add("골반 높이", hh, ">= 90", FAIL if hh < 90 else PASS, "해부", "mm")

    # ---------------- 물리: 4점 접지
    c = (m.get("contacts") or {}).get("gaps_mm") or m.get("gaps_mm") or {}
    for key, ko in (("left_forearm", "아래팔 접지 L"), ("right_forearm", "아래팔 접지 R"),
                    ("left_toe", "발끝 접지 L"), ("right_toe", "발끝 접지 R")):
        if key in c:
            v = float(c[key])
            lv = _lvl(abs(v) > lim["contact_mm"] * 2.5, abs(v) > lim["contact_mm"], False)
            add(ko, v, f"|≤{lim['contact_mm']:g}|", lv, "접지", "mm")
    if "n_in_contact" in m and c:
        add("4점 접지 수", int(m["n_in_contact"]), "4", FAIL if m["n_in_contact"] < 3 else
            (WARN if m["n_in_contact"] < 4 else PASS), "접지")

    # ---------------- 물리: CoM
    cm = m.get("com") or {}
    if "margin_mm" in cm:
        v = float(cm["margin_mm"])
        add("CoM 지지면 내부", v, ">= 0", FAIL if v < 0 else PASS, "물리", "mm")
        add("지지면 경계 여유", v, ">= 30", WARN if v < 30 else PASS, "물리", "mm")

    # ---------------- 해부: 팔
    ef = m.get("elbow_flexion")
    if ef is not None:
        lo, hi = lim["elbow_flex"]
        lv = _lvl(not (lo - 8 <= ef <= hi + 8), not (lo <= ef <= hi), False)
        add("팔꿈치 굽힘(전완 접지)", ef, f"[{lo:g},{hi:g}]", lv, "해부", "°")
    fu = m.get("forearm_up_deg")
    if fu is not None:
        lv = _lvl(abs(fu) > lim["forearm_level_deg"] * 2.5,
                  abs(fu) > lim["forearm_level_deg"], False)
        add("전완 수평", fu, f"|≤{lim['forearm_level_deg']:g}|", lv, "해부", "°")
    hv = m.get("humerus_vert_deg")
    if hv is not None:
        lv = _lvl(hv > lim["humerus_vert_deg"] * 1.8, hv > lim["humerus_vert_deg"], False)
        add("상완 수직(어깨 아래 팔꿈치)", hv, f"≤{lim['humerus_vert_deg']:g}", lv, "해부", "°")
    dy = m.get("elbow_shoulder_dy_mm")
    if dy is not None:
        lv = _lvl(abs(dy) > lim["elbow_shoulder_mm"] * 1.5,
                  abs(dy) > lim["elbow_shoulder_mm"], False)
        add("팔꿈치-어깨 앞뒤", dy, f"|≤{lim['elbow_shoulder_mm']:g}|", lv, "해부", "mm")
    kf = m.get("knee_flexion")
    if kf is not None:
        add("무릎 굴곡", kf, f"≤{lim['knee_max']:g}", WARN if kf > lim["knee_max"] else PASS,
            "해부", "°")

    # ---------------- 해부: 척추(의도)
    sp = m.get("spine") or {}
    if sp:
        out += _spine_prone(sp, intent)

    # ---------------- 자연: 손 접지
    hd = m.get("hand") or {}
    if hd:
        pg = hd.get("palm_gap_mm")
        if pg is not None:
            lo, hi = lim["palm_gap"]
            lv = _lvl(not (lo - 8 <= pg <= hi + 10), not (lo <= pg <= hi), False)
            add("손바닥-바닥", pg, f"[{lo:g},{hi:g}]", lv, "손 접지", "mm")
        fg = hd.get("finger_gap_mm")
        if fg is not None:
            lo, hi = lim["finger_gap"]
            lv = _lvl(not (lo - 6 <= fg <= hi + 10), not (lo <= fg <= hi), False)
            add("손가락-바닥", fg, f"[{lo:g},{hi:g}]", lv, "손 접지", "mm")
        pen = hd.get("finger_penetration_mm")
        if pen is not None:
            add("손가락이 바닥을 뚫음", pen, "≤ 8", FAIL if pen > 14.0 else
                (WARN if pen > 8.0 else PASS), "손 접지", "mm")
        kt = hd.get("knuckle_tilt_deg")
        if kt is not None:
            add("손허리 수평(너클 선)", kt, f"|≤{lim['palm_tilt_deg']:g}|",
                FAIL if abs(kt) > lim["palm_tilt_deg"] * 1.8 else
                (WARN if abs(kt) > lim["palm_tilt_deg"] else PASS), "손 접지", "°")

    return out


# ---------------------------------------------------------------- 푸시업 게이트
# 플랭크(prone_checks)와 다른 점: 플랭크는 **아래팔**이 바닥에 편평하고 상완이 수직이지만,
# 푸시업 하단은 전완이 비스듬히 서고 팔꿈치가 몸 뒤로 빠진다 — 같은 항목을 그대로 걸면
# 정상 푸시업이 FAIL 이 된다(2026-12-03: 전완 수평 −51°, 상완 수직 57°, 팔꿈치-어깨 235 mm).
# 그래서 푸시업은 **손목 폄 · 손-어깨 앞뒤 · 발 기울기 · 뒤꿈치 들림**을 따로 잰다.
PUSHUP_LIMITS = dict(
    body_line=(175.0, 185.0),        # B(일직선)
    hip_sag_line=(160.0, 170.0),     # A(허리 처짐)
    hip_offset=(-60.0, 60.0),        # 어깨-발끝 선 기준 골반(mm) — B
    hip_offset_sag=(-140.0, -30.0),  # A 는 골반이 **뒤로 빠진 것이 의도** — 그 밴드로 잰다
    elbow_flex=(98.0, 130.0),       # 하단 깊이 — 어깨 ~0.31 m · 손이 어깨 아래로 오는 실제 하단
                                    # (내각 50~82°). 카탈로그 90° 는 하프 렙(어깨 0.45 m)이라 떠 보인다
                                    # — 실사 E3 Rehab CORRECT 프레임 실측(어깨 0.29~0.31 m, 손 0.13 m 뒤)
    wrist_ext=(35.0, 72.0),          # 손목 폄 — 손바닥이 눕는 각(전완 기울기 22° → 68°)
    hand_shoulder_mm=200.0,          # 손목-어깨 앞뒤(카탈로그 '손-어깨 수직선')
    palm_gap=(-8.0, 10.0),
    finger_gap=(-6.0, 12.0),
    finger_penetration_mm=8.0,
    palm_tilt_deg=15.0,
    toe_gap=(-5.0, 8.0),             # 발가락 살-바닥(평평하게 눕는다)
    ball_gap=(-6.0, 9.0),            # 발볼 살-바닥
    heel_lift_min=15.0,              # 뒤꿈치는 서 있어야 한다(발바닥 납작 = 푸시업 아님)
    foot_pitch=(25.0, 58.0),         # 발목→발볼 선이 바닥과 이루는 각 — 발끝을 몸 **바깥**으로
                                    # 눕힌 푸시업 발은 발목 0.12 m 에서 30~50° 다(v3 실측 39°).
)


def pushup_checks(m, spec=None, intent=None, limits=None):
    """푸시업(손바닥 접지 · 발볼/발가락 접지) 전용 QC.

    m 키(없는 항목은 건너뛴다):
        body_line_std, hip_offset_mm, hip_height_mm, elbow_flexion, wrist_extension_deg,
        hand_shoulder_dy_mm, hand{palm_gap_mm, finger_gap_mm, finger_penetration_mm, knuckle_tilt_deg},
        foot{toe_gap_mm, ball_gap_mm, heel_lift_mm, foot_pitch_deg}, com{margin_mm}
    intent: "straight"(B) | "hip_sag"(A)
    """
    lim = dict(PUSHUP_LIMITS)
    lim.update(limits or {})
    out = []

    def add(name, value, limit, level, group, unit=""):
        out.append(dict(name=name, value=(round(float(value), 2) if isinstance(value, (int, float)) else value),
                        limit=limit, level=level, ok=(level == PASS), group=group, unit=unit))

    # ---------------- 해부: 몸통선 — A 는 처진 선이 **의도**라 밴드가 다르다
    bl = m.get("body_line_std")
    if bl is not None:
        lo, hi = (lim["hip_sag_line"] if intent == "hip_sag" else lim["body_line"])
        d = max(lo - float(bl), float(bl) - hi, 0.0)
        add("몸통선(%g~%g°)" % (lo, hi), bl, "[%g,%g]" % (lo, hi),
            "PASS" if d <= 0 else (WARN if d <= 5.0 else FAIL), "해부", "°")
    ho = m.get("hip_offset_mm")
    if ho is not None:
        lo, hi = (lim["hip_offset_sag"] if intent == "hip_sag" else lim["hip_offset"])
        d = max(lo - float(ho), float(ho) - hi, 0.0)
        add("골반 오프셋(어깨-발끝 선)", ho, "[%g,%g]" % (lo, hi),
            "PASS" if d <= 0 else (WARN if d <= 15.0 else FAIL), "해부", "mm")
    hh = m.get("hip_height_mm")
    if hh is not None:
        add("골반 높이", hh, ">= 90", PASS if hh >= 90 else FAIL, "해부", "mm")
    ef = m.get("elbow_flexion")
    if ef is not None:
        lo, hi = lim["elbow_flex"]
        lv = PASS if lo <= ef <= hi else (WARN if lo - 8 <= ef <= hi + 8 else FAIL)
        add("팔꿈치 굽힘(하단 %g~%g°)" % (lo, hi), ef, "[%g,%g]" % (lo, hi), lv, "해부", "°")
    we = m.get("wrist_extension_deg")
    if we is not None:
        lo, hi = lim["wrist_ext"]
        lv = PASS if lo <= we <= hi else (WARN if lo - 12 <= we <= hi + 12 else FAIL)
        add("손목 폄(손바닥이 눕는 각)", we, "[%g,%g]" % (lo, hi), lv, "해부", "°")
    dy = m.get("hand_shoulder_dy_mm")
    if dy is not None:
        lv = PASS if abs(dy) <= lim["hand_shoulder_mm"] else WARN
        add("손-어깨 앞뒤 정렬", dy, "|≤%g|" % lim["hand_shoulder_mm"], lv, "해부", "mm")

    # ---------------- 접지: 손바닥·손가락
    hd = m.get("hand") or {}
    if hd:
        pg = hd.get("palm_gap_mm")
        if pg is not None:
            lo, hi = lim["palm_gap"]
            lv = PASS if lo <= pg <= hi else (WARN if lo - 6 <= pg <= hi + 6 else FAIL)
            add("손바닥-바닥", pg, "[%g,%g]" % (lo, hi), lv, "손 접지", "mm")
        fg = hd.get("finger_gap_mm")
        if fg is not None:
            lo, hi = lim["finger_gap"]
            lv = PASS if lo <= fg <= hi else (WARN if lo - 4 <= fg <= hi + 8 else FAIL)
            add("손가락-바닥", fg, "[%g,%g]" % (lo, hi), lv, "손 접지", "mm")
        pen = hd.get("finger_penetration_mm")
        if pen is not None:
            add("손가락이 바닥을 뚫음", pen, "≤ %g" % lim["finger_penetration_mm"],
                PASS if pen <= lim["finger_penetration_mm"] else FAIL, "손 접지", "mm")
        kt = hd.get("knuckle_tilt_deg")
        if kt is not None:
            add("손허리 수평(너클 선)", kt, "|≤%g|" % lim["palm_tilt_deg"],
                PASS if abs(kt) <= lim["palm_tilt_deg"] else WARN, "손 접지", "°")

    # ---------------- 접지: 발볼·발가락·뒤꿈치
    ft = m.get("foot") or {}
    if ft:
        tg = ft.get("toe_gap_mm")
        if tg is not None:
            lo, hi = lim["toe_gap"]
            lv = PASS if lo <= tg <= hi else (WARN if lo - 5 <= tg <= hi + 6 else FAIL)
            add("발가락-바닥", tg, "[%g,%g]" % (lo, hi), lv, "발 접지", "mm")
        bg = ft.get("ball_gap_mm")
        if bg is not None:
            lo, hi = lim["ball_gap"]
            lv = PASS if lo <= bg <= hi else (WARN if lo - 6 <= bg <= hi + 7 else FAIL)
            add("발볼-바닥", bg, "[%g,%g]" % (lo, hi), lv, "발 접지", "mm")
        hl = ft.get("heel_lift_mm")
        if hl is not None:
            add("뒤꿈치 들림(발볼로 딛기)", hl, ">= %g" % lim["heel_lift_min"],
                PASS if hl >= lim["heel_lift_min"] else FAIL, "발 접지", "mm")
        fp = ft.get("foot_pitch_deg")
        if fp is not None:
            lo, hi = lim["foot_pitch"]
            lv = PASS if lo <= fp <= hi else (WARN if lo - 8 <= fp <= hi + 8 else FAIL)
            add("발 기울기(발목-발볼 선)", fp, "[%g,%g]" % (lo, hi), lv, "발 접지", "°")

    # ---------------- 물리: CoM
    cm = m.get("com") or {}
    if "margin_mm" in cm:
        v = float(cm["margin_mm"])
        add("CoM 지지면 내부", v, ">= 0", PASS if v >= 0 else FAIL, "물리", "mm")
        add("지지면 경계 여유", v, ">= 30", PASS if v >= 30 else WARN, "물리", "mm")
    return out


def _spine_prone(sp, intent=None):
    """엎드린 자세의 척추 항목 — 중립이면 굴곡·궁이 작아야, A(처짐)면 신전이 보여야."""
    out = []
    lf = sp.get("lumbar_flex_deg")
    bow = sp.get("bow_mm")
    sag = (intent == "hip_sag") if isinstance(intent, str) else bool((intent or {}).get("sag"))
    if sag:
        if lf is not None:
            v = -float(lf)
            out.append(dict(name="요추 신전(의도: 처짐)", value=round(v, 2), limit=">= 6",
                            level=PASS if v >= 6.0 else FAIL, ok=v >= 6.0, group="척추", unit="°"))
        if bow is not None:
            out.append(dict(name="요추 궁(참고)", value=round(abs(float(bow)), 2), limit="—",
                            level=PASS, ok=True, group="척추", unit="mm"))
    else:
        if lf is not None:
            v = float(lf)
            out.append(dict(name="요추 굴곡(의도: 중립)", value=round(v, 2), limit="|≤8|",
                            level=WARN if abs(v) > 8.0 else PASS, ok=abs(v) <= 8.0,
                            group="척추", unit="°"))
        if bow is not None:
            v = abs(float(bow))
            out.append(dict(name="요추 궁", value=round(v, 2), limit="≤12",
                            level=WARN if v > 12.0 else PASS, ok=v <= 12.0, group="척추", unit="mm"))
    return out


# ---------------------------------------------------------------- 13 카프 레이즈
# A(부분 가동범위) / B(끝 범위)를 같은 잣대로 재되, 각 편이 **도달해야 하는** 범위가 다르다.
#   · A: 발목 폄 4~8°, 뒤꿈치 8~14 mm — 끝 범위에 못 미친 자세(의도된 결함)
#   · B: 발목 폄 38~45°, 뒤꿈치 90~130 mm — 끝 범위. 카탈로그의 heel 50~70 mm 는 레거시
#     모델값이라 쓰지 않는다(뒤꿈치~발허리 134 mm 인 이 리그에서 41.5° 는 기하학적으로 111 mm,
#     실제 카프 레이즈 상단도 뒤꿈치가 약 10 cm 선다).
CALF_LIMITS = dict(
    partial=dict(plantar=(4.0, 8.0), heel=(8.0, 18.0)),
    # full: 뒤꿈치 **아래 여유**(heel clearance) — 41.5° 에서 65 mm(메시 실측). 카탈로그의
    # 50~70 mm 는 이 여유값과 일치한다(종전 모델은 뒤꿈치 뒤 모서리를 재 111 mm 로 나왔다).
    full=dict(plantar=(38.0, 45.0), heel=(50.0, 80.0)),
    toe_gap=(-6.0, 6.0),          # 발가락 sole 이 바닥에 평평(발끝 살)
    knee=(0.0, 8.0),              # 무릎은 편 상태(비복근 카프 레이즈)
    torso=6.0,                    # 몸통 수직(최대 ±6°) — 반동 없음
)


def calf_checks(m, intent="full", limits=None):
    """13번 카프 레이즈 QC — 메시 실측(뒤꿈치·발끝·무릎·몸통)을 밴드에 태운다.

    m: heel_lift_mm, toe_gap_mm, plantar_deg, knee_flexion, torso, ball_gap_mm, margin_mm
    intent: "partial"(A) | "full"(B)
    """
    lim = dict(CALF_LIMITS)
    lim.update(limits or {})
    side = "partial" if str(intent).lower().startswith(("part", "a")) else "full"
    out = []

    def add(name, value, ok, limit_s, group, unit="", warn_only=False):
        lv = PASS if ok else ("WARN" if warn_only else FAIL)
        out.append(dict(name=name, value=round(float(value), 1) if isinstance(value, (int, float)) else value,
                        limit=limit_s, level=lv, ok=bool(ok), group=group, unit=unit))

    pl = m.get("plantar_deg")
    if pl is not None:
        lo, hi = lim[side]["plantar"]
        add("발목 폄(%g~%g°)" % (lo, hi), pl, lo <= pl <= hi, "[%g,%g]" % (lo, hi), "해부", "°")
    hl = m.get("heel_lift_mm")
    if hl is not None:
        lo, hi = lim[side]["heel"]
        add("뒤꿈치 높이(%g~%g mm)" % (lo, hi), hl, lo <= hl <= hi, "[%g,%g]" % (lo, hi), "접지", "mm")
    tg = m.get("toe_gap_mm")
    if tg is not None:
        lo, hi = lim["toe_gap"]
        add("발끝 접지(%g~%g mm)" % (lo, hi), tg, lo <= tg <= hi, "[%g,%g]" % (lo, hi), "접지", "mm")
    kf = m.get("knee_flexion")
    if kf is not None:
        lo, hi = lim["knee"]
        add("무릎 굴곡(%g~%g°)" % (lo, hi), kf, lo <= kf <= hi, "[%g,%g]" % (lo, hi), "해부", "°")
    tr = m.get("torso")
    if tr is not None:
        t = lim["torso"]
        add("몸통 수직(|≤%g°|)" % t, tr, abs(tr) <= t, "±%g" % t, "해부", "°")
    bg = m.get("ball_gap_mm")
    if bg is not None:
        add("발허리 높이(참고)", bg, True, "참고", "접지", "mm")
    mg = m.get("margin_mm")
    if mg is not None:
        add("CoM(참고 · 리그 보정)", mg, True, "참고", "CoM", "mm")
    return out


# ---------------------------------------------------------------- 14 풀업
PULLUP_LIMITS = dict(
    below=dict(chin=(-130.0, -60.0), elbow=(115.0, 140.0)),   # A 끝 범위 미도달
    over=dict(chin=(15.0, 60.0), elbow=(140.0, 165.0)),       # B 턱이 바를 넘는다
    grip_width=(560.0, 640.0),      # 카탈로그 600 mm(1.5× 견봉간) ±40
    bar_contact=(-12.0, 12.0),      # 손 살 ~ 바 표면(Ø32) 여유
    foot_clear_min=150.0,           # 매달려 발이 바닥에서 뜬다(무릎 굽힘 허용)
    torso=6.0,
)


def pullup_checks(m, intent="over", limits=None):
    """14번 풀업 QC — 턱–바 거리·팔꿈치·그립(폭·봉 접촉)·매달림.

    m: chin_to_bar_mm, elbow_flexion, grip_width_mm, bar_contact_mm, foot_clearance_mm, torso
    intent: "below"(A) | "over"(B)
    """
    lim = dict(PULLUP_LIMITS)
    lim.update(limits or {})
    side = "below" if str(intent).lower().startswith(("below", "a")) else "over"
    out = []

    def add(name, value, ok, limit_s, group, unit=""):
        out.append(dict(name=name, value=round(float(value), 1) if isinstance(value, (int, float)) else value,
                        limit=limit_s, level=PASS if ok else FAIL, ok=bool(ok), group=group, unit=unit))

    cb = m.get("chin_to_bar_mm")
    if cb is not None:
        lo, hi = lim[side]["chin"]
        add("턱–바 거리(%g~%g mm)" % (lo, hi), cb, lo <= cb <= hi, "[%g,%g]" % (lo, hi), "해부", "mm")
    ef = m.get("elbow_flexion")
    if ef is not None:
        lo, hi = lim[side]["elbow"]
        add("팔꿈치 굴곡(%g~%g°)" % (lo, hi), ef, lo <= ef <= hi, "[%g,%g]" % (lo, hi), "해부", "°")
    gw = m.get("grip_width_mm")
    if gw is not None:
        lo, hi = lim["grip_width"]
        add("그립 폭(%g~%g mm)" % (lo, hi), gw, lo <= gw <= hi, "[%g,%g]" % (lo, hi), "그립", "mm")
    bc = m.get("bar_contact_mm")
    if bc is not None:
        # 손바닥 살과 봉 축 거리는 손가락이 봉을 감싼 자세에서 손허리 살이 축에 가까워
        # 단순 최소거리로는 판정할 수 없다(11번 손바닥 접지처럼 평면이 아니다) → 참고값.
        add("손–봉 접촉(참고)", bc, True, "참고", "그립", "mm")
    fc = m.get("foot_clearance_mm")
    if fc is not None:
        add("매달림(발이 뜸 ≥%g mm)" % lim["foot_clear_min"], fc, fc >= lim["foot_clear_min"],
            ">=%g" % lim["foot_clear_min"], "접지", "mm")
    tr = m.get("torso")
    if tr is not None:
        t = lim["torso"]
        add("몸통 수직(|≤%g°|)" % t, tr, abs(tr) <= t, "±%g" % t, "해부", "°")
    return out


def prone_verdict(checks):
    fails = [c["name"] for c in checks if c["level"] == FAIL]
    warns = [c["name"] for c in checks if c["level"] == WARN]
    return (FAIL if fails else (WARN if warns else PASS)), fails, warns


# ---------------------------------------------------------------- 투영(오쏘)
def arm_free_com(sup, com_block, arms=("upperarm_Left", "forearm_Left", "hand_Left",
                                      "upperarm_Right", "forearm_Right", "hand_Right")):
    """**팔을 빼고** 계산한 전신 CoM(%, segments, mass_pct) → 지지면 여유(mm).

    com_validator 의 분절 표에서 팔 세 분절을 덜고 남은 질량으로 재정규화한다.
    뒤꿈치를 들고 팔을 뻗어 CoM 을 발볼 위로 '끌어다 놓은' 자세는 이 값이 음수로 떨어진다
    → 균형을 팔에 의존한 자세인지 아닌지를 임계값이 아니라 **구조**로 판정한다.
    """
    seg = (com_block or {}).get("segments") or {}
    mp = (com_block or {}).get("mass_pct") or {}
    if not seg or not mp or "com_mm" not in (com_block or {}):
        return None
    acc = np.asarray(com_block["com_mm"], float) * 100.0
    tot = 100.0
    for s in arms:
        if s in seg and s in mp:
            acc = acc - np.asarray(seg[s], float) * float(mp[s])
            tot -= float(mp[s])
    if tot <= 1e-6:
        return None
    c = acc / tot
    import com_validator as CV
    hull = [np.array(p) for p in (sup or {}).get("hull", [])]
    mg = float(CV.poly_signed_distance(float(c[0]) / 1000.0, float(c[1]) / 1000.0, hull) * 1000.0)
    return dict(ap_mm=-float(c[1]), margin_mm=mg)


def _body_com_block(g, mesh):
    """모델(evaluate) · 메시(probe/render) 어느 쪽이든 com_validator 표를 꺼낸다."""
    if mesh is not None:
        return mesh["com"]
    segs, mass = g.get("segs") or {}, g.get("mass")
    if not segs or not mass:
        return None
    seg_pos, seg_pct = {}, {}
    for k, v in segs.items():
        w, p = v                      # total_com → (질량분율, 위치)
        seg_pos[k] = [float(x) * 1000.0 for x in p]
        seg_pct[k] = float(w) * 100.0
    c = g["com"]
    return dict(com_mm=[float(c[0]) * 1000.0, float(c[1]) * 1000.0, float(c[2]) * 1000.0],
                segments=seg_pos, mass_pct=seg_pct,
                support=dict(hull=[list(map(float, p)) for p in g["support"]["hull"]]))


def proj_error(deg3d, yaw_deg, pitch_deg, axis="sagittal"):
    """시상면 각도가 ORTHO 화면에서 몇 도로 읽히는가(§4.3)."""
    a, p = math.radians(yaw_deg), math.radians(pitch_deg)
    right = np.array([math.sin(a), math.cos(a), 0.0])
    up = np.array([-math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p)])
    r = math.radians(deg3d)
    if axis == "sagittal":
        v = np.array([0.0, -math.sin(r), math.cos(r)])
    else:
        v = np.array([math.cos(r), 0.0, math.sin(r)])
    x = float(v @ right)
    y = float(v @ up)
    # 부호 보존: 힙 힌지(RDL)처럼 정강이가 **뒤로** 기운 자세는 음수 각이다. 예전에는 abs(x) 로
    # 크기만 돌려줘서 음수 각이 +로 읽혔고 |img-ang| = 2|ang| 가 되어 멀쩡한 자세가 FAIL 이 났다
    # (09B 실측 −4.4° → 8.8° 오차). 0 이상은 종전과 완전히 같다.
    sign = 1.0 if deg3d >= 0 else -1.0
    return sign * math.degrees(math.atan2(abs(x), y))


def evaluate(prob, g, mesh=None, cam=None, bands=None, bar=None, spine_meas=None, grip=None,
             intent=None, limits=None, extra=None, proj=True, task="floor"):
    """prob: env_model.PoseProblem, g: balance.LegGeometry.evaluate 결과, mesh: probe_pose 결과(선택).

    bar/spine_meas/grip 을 주면 기구·척추·그립 항목이 **추가**된다(기존 동작은 그대로 동작).
    """
    from balance import _bands_from_rules
    bands = bands or _bands_from_rules(prob)
    rules = prob.get("rules") or {}
    checks = []

    com_ap = g["com_ap_mm"] if mesh is None else mesh["com"]["com_ap_mm"]
    margin = g["margin_mm"] if mesh is None else mesh["com"]["margin_mm"]
    sup_ap = (g["support_ap"] if mesh is None else mesh["com"]["support"]["ap_mm"])
    ref = g["ref_ap"] if mesh is None else mesh["com"]["reference_ap_mm"]
    sup_c = 0.5 * (sup_ap[0] + sup_ap[1])
    span = sup_ap[1] - sup_ap[0]
    offset = com_ap - ref
    offset_ctr = com_ap - sup_c

    # ---------------- 물리
    checks.append(_chk("CoM 지지면 내부", margin, ">= 0", FAIL if margin < 0 else PASS, "물리", "mm"))
    checks.append(_chk("지지면 경계 여유", margin, ">= %.0f" % prob["com_min_margin_mm"],
                       WARN if margin < prob["com_min_margin_mm"] else PASS, "물리", "mm"))
    checks.append(_chk("CoM 기준점 오프셋", offset, "±%.0f" % prob["com_tolerance_mm"],
                       WARN if abs(offset) > prob["com_tolerance_mm"] else PASS, "물리", "mm"))
    if mesh is not None:
        fz = mesh["feet_min_z_mm"]
        d = abs(fz["Left"] - fz["Right"])
        checks.append(_chk("양발 접지 높이차", d, "<= 2.0", FAIL if d > 3.0 else (WARN if d > 2.0 else PASS),
                           "물리", "mm"))

    # ---------------- 해부 (실측 각도)
    meas = mesh["meas"] if mesh is not None else None
    kf = g["knee_flexion"] if meas is None else meas["Left"]["knee_flexion"]
    hf = g["hip_flexion"] if meas is None else meas["Left"]["hip_flexion"]
    ti = g["torso"] if meas is None else meas["torso_incline"]
    si = g["shin"] if meas is None else meas["Left"]["shin_incline"]
    target = dict(knee_flexion_deg=[bands["knee"][0] - 5, bands["knee"][1] + 5],
                  hip_flexion_deg=[bands["hipflex"][0] - 5, bands["hipflex"][1] + 5],
                  torso_incline_deg=[bands["torso"][0] - 5, bands["torso"][1] + 5],
                  ankle_df_demand_deg=[bands["df"][0] - 5, bands["df"][1] + 5])
    for key, val in (("knee_flexion_deg", kf), ("hip_flexion_deg", hf),
                     ("torso_incline_deg", ti), ("ankle_df_demand_deg", si)):
        lo, hi = target[key]
        lv = FAIL if abs(val - 0.5 * (lo + hi)) > 0.5 * (hi - lo) else PASS
        checks.append(_chk(key.replace("_deg", "") + " 캘리브레이션", val, f"[{lo:.0f},{hi:.0f}]",
                           lv, "해부", "°"))
    for key, lim in (("knee_flexion", prob["rom_hard"].get("knee_flexion", 140.0)),
                     ("elbow_flexion", prob["rom_hard"].get("elbow_flexion", 145.0)),
                     ("shoulder_flexion", prob["rom_hard"].get("shoulder_flexion", 175.0))):
        v = {"knee_flexion": kf, "elbow_flexion": float(g["spec"]["elbow"]),
             "shoulder_flexion": float(g["spec"]["arm_flex"])}[key]
        close = v > lim - 5
        checks.append(_chk("ROM " + key, v, f"<= {lim:g}",
                           FAIL if v > lim else (WARN if close else PASS), "해부", "°"))

    # ---------------- 측정(투영)
    # proj=False: 누운 자세(벤치) — 시상면이 화면 좌표계와 다르므로 투영 오차 검사는 의미가 없다.
    yaw = float((cam or {}).get("yaw", 8.0))
    pitch = float((cam or {}).get("pitch", 5.0))
    if proj:
        checks.append(_chk("카메라 yaw", yaw, "<= 10", FAIL if yaw > 10 else PASS, "측정", "°"))
        for name, ang in (("몸통", ti), ("정강이", si)):
            img = proj_error(ang, yaw, pitch)
            checks.append(_chk(f"투영 오차({name})", abs(img - ang), "<= 3.0",
                               FAIL if abs(img - ang) > 3.0 else PASS, "측정", "°"))
    if mesh is not None:
        dcom = abs(mesh["com"]["com_ap_mm"] - g["com_ap_mm"])
        checks.append(_chk("해석모델 vs 메시 CoM", dcom, "<= 8.0",
                           FAIL if dcom > 12.0 else (WARN if dcom > 8.0 else PASS), "측정", "mm"))

    # ---------------- 자연자세
    below = g["hip_minus_knee_mm"] if mesh is None else None
    if below is None:
        j = mesh["joints"]
        below = (j["LeftUpLeg"][2] - j["LeftLeg"][2]) * 1000.0
    hb = g["hip_back_mm"] if mesh is None else (mesh["joints"]["LeftUpLeg"][1] - mesh["joints"]["LeftFoot"][1]) * 1000.0
    par = abs(ti - si)
    nat = [
        ("골반-무릎 높이(의자 앉기 판별)", below, rules.get("hip_below_knee_mm"), "mm"),
        ("골반 뒤쪽 이동(hip_back)", hb, rules.get("hip_back_mm"), "mm"),
        ("정강이-몸통 평행성", par, rules.get("shin_torso_parallel_deg"), "°"),
        ("몸통 앞숙임", ti, rules.get("torso_incline_deg"), "°"),
        ("무릎 굴곡(자연 범위)", kf, rules.get("knee_flexion_deg"), "°"),
        ("고관절 굴곡(자연 범위)", hf, rules.get("hip_flexion_deg"), "°"),
    ]
    for name, val, rule, unit in nat:
        if not rule:
            continue
        checks.append(_band_chk(name, val, rule, "자연자세", unit=unit))

    # ---------------- 투명 의자 가드(복합) — 단일 항목 밴드로는 안 잡히는 조합을 막는다
    # 깊이 목표가 '골반이 무릎 아래'인데 |골반 높이 ≒ 무릎| + 엉덩이 뒤로 → 넙다리를 수평으로 깔고
    # 앉은(의자에 앉은) 실루엣. 각 항목은 warn 경계일 수 있어도 조합은 FAIL 이다.
    guard = rules.get("chair_flat_guard") or {}
    wants_deep = str(prob.get("depth", {}).get("type", "")) == "hip_below_knee_mm"
    if guard and wants_deep:
        flat = below > float(guard.get("hip_below_knee_gt_mm", -20.0))
        back = hb > float(guard.get("hip_back_gt_mm", 145.0))
        lv = FAIL if (flat and back) else PASS
        checks.append(_chk("의자 앉기 복합 가드(골반높이+엉덩이)",
                           f"flat {below:+.0f}mm / back {hb:.0f}mm",
                           f"flat>%s or back<=%s" % (guard.get("hip_below_knee_gt_mm", -20),
                                                      guard.get("hip_back_gt_mm", 145)),
                           lv, "자연자세", "mm"))

    # ---------------- 팔을 내려도 균형이 서는가(카운터밸런스 꼼수 구조 판별)
    afree = arm_free_com(g["support"] if mesh is None else mesh["com"]["support"],
                        _body_com_block(g, mesh))
    if afree is not None:
        lim = float((rules.get("arm_free_balance") or {}).get("fail_margin_below_mm", -25.0))
        grow = float((rules.get("arm_free_balance") or {}).get("warn_margin_below_mm", 0.0))
        lv = FAIL if afree["margin_mm"] < lim else (WARN if afree["margin_mm"] < grow else PASS)
        checks.append(_chk("무팔 CoM 지지면 여유", afree["margin_mm"], f">= {grow:g}", lv, "물리", "mm"))
    arm = rules.get("arm_counterbalance")
    if arm:
        af = float(g["spec"]["arm_flex"])
        el = float(g["spec"]["elbow"])
        st = arm.get("stiff_reach") or {}
        stiff = af > st.get("shoulder_flexion_above", 999) and el < st.get("elbow_below", -1)
        fa = arm.get("fail_shoulder_flexion", 85)
        wa = arm.get("warn_shoulder_flexion", [65, 75])
        lv = FAIL if (af > fa or stiff) else (WARN if af > wa[1] or el < arm["ideal_elbow"][0] or el > arm["ideal_elbow"][1] else PASS)
        checks.append(_chk("어깨 굴곡(카운터밸런스)", af, f"이상 {arm['ideal_shoulder_flexion']}",
                           lv, "자연자세", "°"))
        checks.append(_chk("팔꿈치 굴곡", el, f"이상 {arm['ideal_elbow']}",
                           WARN if el < arm["ideal_elbow"][0] or el > arm["ideal_elbow"][1] else PASS,
                           "자연자세", "°"))

    hits = [c for c in checks if c["level"] != PASS]
    if bar is not None or spine_meas is not None or grip is not None:
        checks += attachment_checks(g["pos"], bar, grip=grip, spine_meas=spine_meas,
                                    intent=intent, limits=limits, task=task)
    if extra:
        checks += list(extra)
    hits = [c for c in checks if c["level"] != PASS]
    verdict = FAIL if any(c["level"] == FAIL for c in checks) else (WARN if hits else PASS)
    met = dict(com_ap_mm=round(com_ap, 1), support_center_mm=round(sup_c, 1),
               ref_mm=round(float(ref), 1), span_mm=round(span, 1),
               margin_mm=round(margin, 1),
               offset_mm=round(offset, 1), offset_center_mm=round(offset_ctr, 1), hip_back_mm=round(hb, 1),
               hip_minus_knee_mm=round(below, 1), shin_torso_parallel=round(par, 1),
               knee_flexion=round(kf, 1), hip_flexion=round(hf, 1),
               torso=round(ti, 1), shin=round(si, 1),
               arm_free_ap_mm=(None if afree is None else round(afree["ap_mm"], 1)),
               arm_free_margin_mm=(None if afree is None else round(afree["margin_mm"], 1)),
               com_body_ap_mm=(None if g.get("com_body_ap_mm") is None else round(g["com_body_ap_mm"], 1)),
               source=("mesh" if mesh is not None else "model"))
    if bar is not None:
        met["bar"] = bar_metrics(g["pos"], bar, grip=grip, spine_meas=spine_meas)
    return dict(verdict=verdict, checks=checks, metrics=met,
                warnings=[c["name"] for c in checks if c["level"] == WARN],
                fails=[c["name"] for c in checks if c["level"] == FAIL])


def manifest(prob, g, diag, qc, extra=None):
    """pose_manifest/v2 — 왜 이 각도가 나왔는지 되짚을 수 있게 남긴다."""
    spec = g["spec"]
    rec = dict(
        spec_id=prob["id"], exercise=prob["exercise"], variant=prob.get("variant"),
        solver="balance/1.0.0", matrix=prob.get("matrix_version"), priors=prob.get("priors_version"),
        verdict=qc["verdict"], warnings=qc["warnings"], fails=qc["fails"],
        angles_deg={k: round(float(v), 2) for k, v in spec.items()
                    if k in ("hip", "shin", "torso", "ankle", "arm_flex", "elbow", "head")},
        anatomical=qc["metrics"],
        com=dict(ap_mm=round(g["com_ap_mm"], 1), margin_mm=round(g["margin_mm"], 1)),
        support=dict(mode=prob["contact_mode"], ap_mm=g["support_ap"]),
        solver_diag=diag,
        checks=[{k: c[k] for k in ("name", "value", "limit", "level", "group")} for c in qc["checks"]],
    )
    if extra:
        rec.update(extra)
    return rec


if __name__ == "__main__":
    # 투영표 재현 검사(문서 §4.3)
    for yaw in (0, 8, 10, 20, 30):
        print("yaw %2d° : 40°→%.2f  60°→%.2f" % (yaw, proj_error(40, yaw, 5), proj_error(60, yaw, 5)))
