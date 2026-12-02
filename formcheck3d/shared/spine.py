"""spine — 요추·흉추 **분절 척추 굴곡**. `pose_v4` 를 고치지 않는 **추가(additive)** 모듈.

`pose_v4.solve` 는 몸통 회전을 네 뼈에 고정 비율로 나눈다
(Hips 0.85·t, Spine02 0.90·t, Spine01 0.95·t, Spine 1.00·t).
그래서 척추는 **거의 강체**이고, 몸통 숙임은 사실상 골반 한 관절에서 나온다.
03번 데드리프트의 A(허리 말림) vs B(중립 척추)는 바로 이 분배가 다르다 —
같은 몸통 숙임에서 **요추가 더 굽고 골반이 덜 돌아간** 자세다.

설계: 분배만 바꾸고 **누적 각은 보존**한다.

    Hips    = 0.85·t + pelvis_delta
    Spine02 = 0.90·t + pelvis_delta + lumbar[0]
    Spine01 = 0.95·t + pelvis_delta + lumbar[0] + lumbar[1]
    Spine   = 1.00·t + pelvis_delta + Σlumbar + thoracic

  → `pelvis_delta + Σlumbar + thoracic = 0` 이면 어깨선(Spine) 방향이 중립과 **같다**.
     즉 "몸통 각도는 그대로, 허리만 말린" A/B 단일변수가 성립한다.
  neutral(모든 delta 0)은 pose_v4 와 **완전히 같은** 값이다(회귀 없음).

    import spine as SP
    D = SP.apply(P4.solve(rig, spec), torso=45.0, profile="lumbar_flexed")
    m = SP.measure(pos)          # lumbar_flex_deg, thoracic_flex_deg, bow_mm, radius_m …

각도 규약은 pose_v4 와 같다(+ = 앞숙임).
"""
from __future__ import annotations

import math

import numpy as np

SPINE_BONES = ("Hips", "Spine02", "Spine01", "Spine")

# profile = (pelvis_delta, lumbar[0], lumbar[1], thoracic)  [deg]  — 합 = 0 (어깨선 보존)
PROFILES = {
    # 중립 척추: pose_v4 기본 분배 그대로(허리·흉추가 골반과 함께 강체로 선다)
    "neutral": dict(pelvis=0.0, lumbar=(0.0, 0.0), thoracic=0.0,
                    label="중립 척추", en="NEUTRAL SPINE"),
    # 허리 말림(butt wink): 골반은 덜 돌고(후방경사) 요추 두 관절이 그만큼 더 굽는다
    "lumbar_flexed": dict(pelvis=-12.0, lumbar=(6.0, 6.0), thoracic=0.0,
                          label="허리 말림", en="LUMBAR FLEXION"),
    # 흉추 과굴곡(05·12 RIBS FLARED 계열) — 미리 정의만 해 둔다
    "thoracic_flexed": dict(pelvis=0.0, lumbar=(0.0, 0.0), thoracic=14.0,
                            label="흉추 굴곡", en="THORACIC FLEXION"),
    # 누운 자세(04 벤치프레스 hip lift·12 힙쓰러스트) — 골반 **전방경사** + 요추 **아치**.
    # 합 0 이라 어께선(Spine 방향)은 중립과 같은 성분으로 둔다: "몸통은 그대로, 허리만 꺾인" A/B 단일변수.
    # (상배부 접점이 어께뼈 높이(Spine)에 있으므로 이 프로파일이 골반을 50 mm 이상 띄운다)
    "bench_arched": dict(pelvis=-7.5, lumbar=(3.75, 3.75), thoracic=0.0,
                         label="골반 들림·요추 아치", en="HIPS LIFTED · ARCHED"),
    # 서서 하는 프레스(05 오버헤드·12 계열) — 갈비 들림(RIBS FLARED): 골반 **전방경사** +
    # 요추 **신전**(음수) + 흔추 살짝 신전. 합 ≈ -5° 라 어께선은 거의 그대로,
    # "몸통은 세우고 갈비만 든" A/B 단일변수가 된다.
    "lumbar_extended": dict(pelvis=8.0, lumbar=(-4.5, -4.5), thoracic=-3.0,
                            label="갈비 들림·요추 신전", en="RIBS FLARED · LUMBAR EXTENSION"),
}


def _rq(deg, axis="x"):
    import pose_bl as PB
    return PB.rq(float(deg), axis)


def chain(torso_deg, profile="neutral", pelvis=None, lumbar=None, thoracic=None,
          head_deg=0.0):
    """몸통 숙임 → 네 척추 뼈의 **절대 회전각**(도). profile 보다 개별 인자가 우선한다."""
    pr = PROFILES.get(profile, PROFILES["neutral"])
    p = float(pr["pelvis"] if pelvis is None else pelvis)
    lu = tuple(pr["lumbar"] if lumbar is None else lumbar)
    th = float(pr["thoracic"] if thoracic is None else thoracic)
    t = float(torso_deg)
    return dict(Hips=t * 0.85 + p,
                Spine02=t * 0.90 + p + lu[0],
                Spine01=t * 0.95 + p + lu[0] + lu[1],
                Spine=t * 1.00 + p + lu[0] + lu[1] + th,
                neck=t * 0.97 + head_deg * 0.5,
                Head=t * 0.90 + head_deg,
                _profile=profile, _sum_delta=p + lu[0] + lu[1] + th)


def apply(D, torso_deg, profile="neutral", head_deg=None, **kw):
    """pose_v4.solve() 가 낸 D 에서 척추 네 뼈만 다시 쓴다(다른 뼈는 그대로)."""
    out = dict(D)
    ch = chain(torso_deg, profile=profile, **kw)
    for b in SPINE_BONES:
        out[b] = _rq(ch[b])
    return out


def _seg_angle(a, b):
    """a→b 벡터의 **앞숙임 각**(도). + = 앞(-Y)으로 기울었다."""
    d = np.asarray(b, float) - np.asarray(a, float)
    return math.degrees(math.atan2(-d[1], d[2]))


def measure(pos, torso_deg=None):
    """포즈된 관절 좌표에서 척추 분절 각·굴곡·곡률을 되읽는다.

    pelvis   = Hips→Spine02 구간(골반)
    lumbar1  = Spine02→Spine01, lumbar2 = Spine01→Spine
    thoracic = Spine→neck
    """
    P = {k: np.asarray(v, float) for k, v in pos.items()}
    seg = dict(pelvis=_seg_angle(P["Hips"], P["Spine02"]),
               lumbar1=_seg_angle(P["Spine02"], P["Spine01"]),
               lumbar2=_seg_angle(P["Spine01"], P["Spine"]),
               thoracic=_seg_angle(P["Spine"], P["neck"]))
    j = dict(at_Spine02=seg["lumbar1"] - seg["pelvis"],
             at_Spine01=seg["lumbar2"] - seg["lumbar1"],
             at_Spine=seg["thoracic"] - seg["lumbar2"])
    lumbar_total = seg["lumbar2"] - seg["pelvis"]        # 골반 → 요추 상단
    thoracic_total = seg["thoracic"] - seg["lumbar2"]

    # 곡률: Hips→Spine 직선에서 Spine02·Spine01 이 벗어난 최대 거리(mm)
    a, b = P["Hips"], P["Spine"]
    ab = b - a
    L = float(np.linalg.norm(ab)) or 1e-9
    n = np.array([0.0, ab[2], -ab[1]]) / L               # 시상면 수직(앞쪽 +)
    bow = 0.0
    for k in ("Spine02", "Spine01"):
        d = float((P[k] - a) @ n)
        if abs(d) > abs(bow):
            bow = d
    costa = abs(torso_deg if torso_deg is not None else _seg_angle(P["Hips"], P["neck"]))
    # 근사 곡률 반지름: 현 길이 L, 궁 높이 h → R = L²/(8h) + h/2
    h = abs(bow)
    R = (L * L / (8 * h) + h / 2) if h > 1e-6 else float("inf")
    return dict(seg=seg, joint=j, lumbar_flex_deg=lumbar_total, thoracic_flex_deg=thoracic_total,
                pelvis_deg=seg["pelvis"], bow_mm=bow * 1000.0, radius_m=R,
                chord_m=L, torso_incline=costa)


def checks(meas, intent=None, limits=None):
    """QC 항목 — 척추 굴곡(의도 대비) + 곡률. `qc.evaluate` 에 넘길 dict 목록.

    intent: neutral | flexed | extended(누운 자세의 요추 과신전 — 부호가 반대다)
    """
    lim = dict(neutral_max=10.0, flexed_min=14.0, flexed_max=40.0, bow_flexed_min=8.0,
               bow_neutral_max=10.0, thoracic_max=25.0, extended_min=8.0, extended_max=40.0)
    lim.update(limits or {})
    out = []
    lf = float(meas["lumbar_flex_deg"])
    intent = intent or "neutral"
    if intent in ("extended", "lumbar_extended"):
        # 누운 자세의 아치(골반 들림)는 **궁 높이(굽은 정도)** 로 판정한다.
        # `lumbar_flex_deg` 는 골반 회전이 지배해서 누운 아치와 선 자세의 말림이 같은 부호로 나온다
        # (04 실측: 아치 +6.1° / 03 말림 +19.0°) → 부호로 의도를 구분할 수 없다.
        bow = abs(float(meas["bow_mm"]))
        ok = bow >= lim["extended_min"]
        out.append(dict(name="요추 아치(의도: 골반 들림)", value=round(bow, 1),
                        limit=f">= {lim['extended_min']:g}",
                        level="PASS" if ok else "FAIL", ok=ok, group="척추", unit="mm"))
        out.append(dict(name="요추 분절각(참고)", value=round(lf, 1), limit="—",
                        level="PASS", ok=True, group="척추", unit="°"))
        return out
        ok2 = abs(float(meas["bow_mm"])) >= lim["bow_flexed_min"]
        out.append(dict(name="요추 곡률(궁 높이)", value=round(meas["bow_mm"], 1),
                        limit=f">= {lim['bow_flexed_min']:g}", level="PASS" if ok2 else "FAIL",
                        ok=ok2, group="척추", unit="mm"))
    elif intent == "flexed":
        ok = lim["flexed_min"] <= lf <= lim["flexed_max"]
        lv = "PASS" if ok else "FAIL"
        out.append(dict(name="요추 굴곡(의도: 말림)", value=round(lf, 1),
                        limit=f"[{lim['flexed_min']:g},{lim['flexed_max']:g}]", level=lv,
                        ok=ok, group="척추", unit="°"))
        ok2 = abs(float(meas["bow_mm"])) >= lim["bow_flexed_min"]
        out.append(dict(name="요추 곡률(궁 높이)", value=round(meas["bow_mm"], 1),
                        limit=f">= {lim['bow_flexed_min']:g}", level="PASS" if ok2 else "FAIL",
                        ok=ok2, group="척추", unit="mm"))
    else:
        ok = lf <= lim["neutral_max"]
        out.append(dict(name="요추 굴곡(의도: 중립)", value=round(lf, 1),
                        limit=f"<= {lim['neutral_max']:g}", level="PASS" if ok else "WARN",
                        ok=ok, group="척추", unit="°"))
        ok2 = abs(float(meas["bow_mm"])) <= lim["bow_neutral_max"]
        out.append(dict(name="요추 곡률(궁 높이)", value=round(meas["bow_mm"], 1),
                        limit=f"<= {lim['bow_neutral_max']:g}", level="PASS" if ok2 else "WARN",
                        ok=ok2, group="척추", unit="mm"))
    ok3 = abs(float(meas["thoracic_flex_deg"])) <= lim["thoracic_max"]
    out.append(dict(name="흉추 굴곡", value=round(float(meas["thoracic_flex_deg"]), 1),
                    limit=f"<= {lim['thoracic_max']:g}", level="PASS" if ok3 else "WARN",
                    ok=ok3, group="척추", unit="°"))
    return out


def ab_separation(meas_a, meas_b, min_lumbar_deg=10.0, controls=None):
    """A/B 단일변수 게이트 — **요추만** 벌어졌고 나머지는 같아야 한다.

    controls: {"name": (값A, 값B, 허용차)} — 예: 무릎 굴곡·정강이·바-정강이 거리·CoM.
    """
    d = float(meas_a["lumbar_flex_deg"]) - float(meas_b["lumbar_flex_deg"])
    out = [dict(name="A/B 요추 굴곡 차", value=round(d, 1), limit=f">= {min_lumbar_deg:g}",
                level="PASS" if abs(d) >= min_lumbar_deg else "FAIL",
                ok=abs(d) >= min_lumbar_deg, group="A/B", unit="°")]
    for name, (va, vb, tol) in (controls or {}).items():
        dif = float(va) - float(vb)
        ok = abs(dif) <= tol
        out.append(dict(name=f"A/B 통제 {name}", value=round(dif, 1), limit=f"±{tol:g}",
                        level="PASS" if ok else "FAIL", ok=ok, group="A/B", unit=""))
    return out


if __name__ == "__main__":
    for t in (45.0,):
        for prof in ("neutral", "lumbar_flexed"):
            ch = chain(t, prof)
            print("%-14s t=%.0f  Hips %6.2f Spine02 %6.2f Spine01 %6.2f Spine %6.2f  (Σdelta %+.1f)"
                  % (prof, t, ch["Hips"], ch["Spine02"], ch["Spine01"], ch["Spine"], ch["_sum_delta"]))
