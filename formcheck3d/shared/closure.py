"""closure — 접지 + 깊이 → 2-link 폐쇄(무릎·정강이 각). **최적화 아님, 닫힌 식**.

`HUMAN_POSE_ARCHITECTURE.md` §3.5 1단계의 구현체.

  발 접지가 고정되고 골반 높이(h)와 골반의 앞뒤 위치(d = hip_back)가 정해지면
  넙다리·정강이 2-link 는 기하학적으로 닫힌다. 남는 자유도(몸통·팔)만 최적화 대상이다.

    knee = 발목 + L2·(앞 sin b, 위 cos b)
    hip  = knee + L1·(−앞 sin a, 위 cos a)      ← 골반이 무릎보다 뒤
    d = L1 sin a − L2 sin b        (hip_back, +면 골반이 발목보다 뒤)
    h = L1 cos a + L2 cos b        (hip_height, 발목 위)

  여기서 b 가 곧 **체중부하 발목 배굴곡 요구량**이다(정강이 앞기울기). 이 값이 ROM 을 넘으면
  수리안(깊이↓ / 골반 뒤로 / 뒤꿈치 들기 / 스탠스 변경)을 비용순으로 낸다.
"""
from __future__ import annotations

import math

DEFAULTS = dict(thigh=0.38861, shank=0.39608, leg_out_deg=12.0, shin_out_deg=0.0)


def sagittal_lengths(L1=DEFAULTS["thigh"], L2=DEFAULTS["shank"],
                     leg_out_deg=DEFAULTS["leg_out_deg"], shin_out_deg=DEFAULTS["shin_out_deg"]):
    """pose_v4 는 넙다리·정강이 방향에 전두면 성분(sin leg_out)을 섞는다.
    → 시상면 투영 길이는 L·cos(leg_out). 폐쇄식은 이 투영 길이로 푼다."""
    return L1 * math.cos(math.radians(leg_out_deg)), L2 * math.cos(math.radians(shin_out_deg))


def forward(a, b, L1=None, L2=None, leg_out_deg=DEFAULTS["leg_out_deg"],
            shin_out_deg=DEFAULTS["shin_out_deg"]):
    """(a,b) → (hip_back d, hip_height h) m.

    L1/L2 를 주지 않으면 **시상면 투영 길이**(solve_leg 과 같은 각자)를 쓴다.
    (원래 한 변이 raw 길이를 썼기 때문에 forward→solve_leg 왕복이 2.2%(cos 12°) 어긋났다)
    """
    if L1 is None or L2 is None:
        l1, l2 = sagittal_lengths(L1 or DEFAULTS["thigh"], L2 or DEFAULTS["shank"],
                                  leg_out_deg, shin_out_deg)
    else:
        l1, l2 = L1, L2
    ra, rb = math.radians(a), math.radians(b)
    return l1 * math.sin(ra) - l2 * math.sin(rb), l1 * math.cos(ra) + l2 * math.cos(rb)


def solve_leg(hip_height, hip_back, L1=None, L2=None,
              leg_out_deg=DEFAULTS["leg_out_deg"], shin_out_deg=DEFAULTS["shin_out_deg"]):
    """(h, d) → (a, b, knee_flexion).  스쿼트는 무릎이 앞으로 나가는 해(분기)를 쓴다."""
    l1, l2 = sagittal_lengths(L1 or DEFAULTS["thigh"], L2 or DEFAULTS["shank"],
                              leg_out_deg, shin_out_deg)
    D = math.hypot(hip_back, hip_height)
    out = dict(hip_back_m=float(hip_back), hip_height_m=float(hip_height), dist_m=D,
               L1_sag=l1, L2_sag=l2)
    if D > l1 + l2 - 1e-6:
        out.update(feasible=False, reason="out_of_reach", reach_m=l1 + l2)
        return out
    if D < abs(l1 - l2) + 1e-6:
        out.update(feasible=False, reason="too_close")
        return out
    # 무릎 내부각(코사인 법칙) → 무릎 굴곡
    cos_k = (l1 * l1 + l2 * l2 - D * D) / (2 * l1 * l2)
    knee = 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_k))))
    # 고관절→발목 방향에서 넙다리가 무릎 쪽으로 벌어진 각
    cos_f = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D)
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, cos_f))))
    psi = math.degrees(math.atan2(hip_back, hip_height))     # 고관절→발목 방향(앞으로 기운 각)
    a = psi + alpha                                          # 넙다리는 그보다 앞으로
    # b: 정강이 앞기울기 — hip = knee + L1(−앞 sin a, 위 cos a) 이고 hip_back 은 ankle 기준
    #    h = L1 cos a + L2 cos b  →  cos b = (h − L1 cos a) / L2
    cb = (hip_height - l1 * math.cos(math.radians(a))) / l2
    b = math.degrees(math.acos(max(-1.0, min(1.0, cb))))
    out.update(feasible=True, hip_deg=a, shin_deg=b, knee_flexion_deg=knee,
               hip_flexion_from_torso=None)
    # 검산(폐쇄식 자기일관성)
    d2, h2 = forward(a, b, l1, l2)
    out["residual_mm"] = round(1000 * math.hypot(d2 - hip_back, h2 - hip_height), 3)
    return out


def demand_at_depth(hip_height, hip_back, **kw):
    """그 깊이·골반 위치에서 필요한 배굴곡(= b)과 무릎 굴곡."""
    return solve_leg(hip_height, hip_back, **kw)


def df_margin(shin_deg, df_available_deg):
    """양수면 여유, 음수면 ROM 초과."""
    return float(df_available_deg - shin_deg)


REPAIR_ORDER = [
    ("depth_up", "깊이 줄이기"),          # 가장 싸다(카드가 전달하려는 깊이는 줄지만 자세는 산다)
    ("hip_back_more", "골반을 더 뒤로"),   # 'sit back' 큐 — DF 요구를 낮춘다
    ("heel_lift", "뒤꿈치 들기(환경)"),    # 지지면 축소·무릎 모멘트 ↑
    ("stance_change", "스탠스·발끝 각"),   # A/B 단일변수 위반 위험 → 마지막
]


def repair_options(hip_height, hip_back, df_available_deg, knee_hard_deg=140.0,
                   L1=None, L2=None, **kw):
    """DF 초과 시 비용순 수리안을 수치와 함께 낸다.

    각 수리안은 'DF 요구를 df_available 로 낮추는 최소 변경'을 계산해 제시한다.
    """
    cur = solve_leg(hip_height, hip_back, L1=L1, L2=L2, **kw)
    if not cur.get("feasible"):
        return cur, []
    need = cur["shin_deg"] - df_available_deg
    if need <= 0:
        return cur, []
    opts = []
    # ① 깊이 줄이기: hip_height 를 올린다
    lo, hi = hip_height, hip_height + 0.35
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if solve_leg(mid, hip_back, L1=L1, L2=L2, **kw)["shin_deg"] > df_available_deg:
            lo = mid
        else:
            hi = mid
    o1 = solve_leg(hi, hip_back, L1=L1, L2=L2, **kw)
    opts.append(dict(kind="depth_up", label=REPAIR_ORDER[0][1],
                     delta={"hip_height_mm": round((hi - hip_height) * 1000, 1)},
                     result={"shin_deg": round(o1["shin_deg"], 1),
                             "knee_flexion_deg": round(o1["knee_flexion_deg"], 1),
                             "hip_back_mm": round(hip_back * 1000, 1)}))
    # ② 골반 더 뒤로: hip_back 을 늘린다 (같은 깊이)
    lo, hi = hip_back, hip_back + 0.35
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if solve_leg(hip_height, mid, L1=L1, L2=L2, **kw)["shin_deg"] > df_available_deg:
            lo = mid
        else:
            hi = mid
    o2 = solve_leg(hip_height, hi, L1=L1, L2=L2, **kw)
    opts.append(dict(kind="hip_back_more", label=REPAIR_ORDER[1][1],
                     delta={"hip_back_mm": round((hi - hip_back) * 1000, 1)},
                     result={"shin_deg": round(o2["shin_deg"], 1),
                             "knee_flexion_deg": round(o2["knee_flexion_deg"], 1),
                             "hip_height_mm": round(hip_height * 1000, 1)}))
    # ③ 뒤꿈치 들기: 필요한 발 pitch(도) — 뒤꿈치를 h 만큼 들면 같은 정강이 각에서 DF 요구가 줄어든다
    heel_mm_needed = math.tan(math.radians(need)) * 0.20 * 1000  # 발볼~뒤꿈치 0.20 m 가정
    opts.append(dict(kind="heel_lift", label=REPAIR_ORDER[2][1],
                     delta={"heel_lift_mm": round(heel_mm_needed, 0)},
                     result={"shin_deg": round(df_available_deg, 1)},
                     side_effect="지지면 278→108mm, 무릎 모멘트 ↑"))
    opts.append(dict(kind="stance_change", label=REPAIR_ORDER[3][1],
                     delta={"note": "발 간격↑·발끝 외회전↑ → 시상면 배굴곡 요구 ↓"},
                     result={}, side_effect="A/B 단일변수 위반 위험"))
    for o in opts:
        o["estimated"] = o["kind"] not in ("depth_up", "hip_back_more")
    return cur, opts


# ---------------------------------------------------------------- 검산(매트릭스 표)
def table_check(rows, L1=0.42, L2=0.42, tol_deg=2.0, leg_out_deg=0.0, shin_out_deg=0.0):
    """env_biomechanics_matrix.json 의 closure_tables.squat 행을 식으로 재현해 본다.

    표의 model 은 "넙다리=정강이=0.42 m" 단순화를 썼다(파일 안에 적렸 있음). 그래서 기본값도
    0.42/0.42 · leg_out 0 이다 — 리그 실측(0.3886/0.3961 · leg_out 12°)을 넣으면 같은 깊이에서
    무릎 굴곡이 약 −8°, 정강이가 약 −4.6° 작게 나온다(투영 길이가 2% 짧기 때문).
    """
    out = []
    for r in rows:
        kf = r["knee_flexion_deg"]
        for key, v in r.items():
            if not key.startswith("hip_back_"):
                continue
            hb = float(key.split("_")[-1].replace("cm", "")) / 100.0
            h = v["hip_height_m"]
            got = solve_leg(h, hb, L1=L1, L2=L2, leg_out_deg=leg_out_deg, shin_out_deg=shin_out_deg)
            # 표는 마네킹 각도가 아니라 해부 각도 기준 → 무릎 굴곡으로 비교
            e_k = got["knee_flexion_deg"] - kf
            e_s = got["shin_deg"] - v["ankle_df_demand_deg"]
            out.append(dict(knee_flexion_target=kf, hip_back_cm=hb * 100,
                            hip_height=h,
                            knee_flexion_from_closure=round(got["knee_flexion_deg"], 1),
                            shin_from_closure=round(got["shin_deg"], 1),
                            shin_table=v["ankle_df_demand_deg"],
                            shin_err=round(e_s, 1),
                            knee_err=round(e_k, 1),
                            ok=(abs(e_k) <= tol_deg and abs(e_s) <= tol_deg)))
    return out


if __name__ == "__main__":
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    m = json.load(open(os.path.join(here, "env_biomechanics_matrix.json")))
    rows = m["closure_tables"]["squat"]["rows"]
    print("closure table check (L1/L2 = 리그 실측 0.3886/0.3961):")
    bad = 0
    for r in table_check(rows):
        print("  kf %3d hip_back %5.0fmm  →  kf_calc %5.1f  shin %5.1f (표 %5.1f, err %+5.1f)"
              % (r["knee_flexion_target"], r["hip_back_cm"], r["knee_flexion_from_closure"],
                 r["shin_from_closure"], r["shin_table"], r["shin_err"]))
        bad += 0 if r["ok"] else 1
    print("rows off tolerance:", bad)
    for hb, h in ((0.158, 0.351), (0.140, 0.264), (0.137, 0.267)):
        r = solve_leg(h, hb)
        print("h %.3f hb %.3f → a %.1f b %.1f knee %.1f residual %s"
              % (h, hb, r["hip_deg"], r["shin_deg"], r["knee_flexion_deg"], r["residual_mm"]))
