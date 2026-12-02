"""foot_level — 마네킹 좌·우 발 접지 평탄화(공용). 순수 수치 루틴(Blender 없이 돈다).

왜 단순 대입(gain 0.9)을 쓰지 않는가
    리그는 오른 정강이가 12.6 mm 짧고 오른 발바닥이 ~2° 기울어져 있다. 뒤꿈치를 든 자세(발목 26°)에서는
    (발끝 z − 뒤꿈치 z) 응답이 둔해져 단순 대입이 **발산**한다(실측: probe 3회 누적으로 오른 발목 47.9°,
    한쪽 뒤꿈치만 9 mm 들린 자세가 나왔다).

왜 2변수 뉴턴도 안 쓰는가
    residual 의 절반은 '접지 정점 선택'이라는 **불연속** 측정이다(발끝 정점이 바뀌면 값이 계단처럼 튄다).
    유한차분 자코비언이 그 계단을 먹으면 스텝이 엉뚱한 방향으로 튀어 진동한다(실측: ankle_R 29.6↔33.6 반복).
    → 두 변수를 **분리**하고 각각 감쇠 시컨트로 푼다. 결합은 바깥 반복으로 흡수한다.

      shin_R  ← gap    (오른발 최저 z − 왼발 최저 z)      : 정강이 각이 발 높이를 정한다
      ankle_R ← pitch  (오른 뒤꿈치 z − 왼 뒤꿈치 z)      : 발목 각이 발바닥 평면을 정한다
"""
from __future__ import annotations


def _secant(f, x, dx, damp):
    f0 = f(x)
    f1 = f(x + dx)
    d = (f1 - f0) / dx
    if abs(d) < 1e-9:
        return 0.0, f0
    return -damp * f0 / d, f0


def solve_level(measure, ankle0, shin0, tol_gap=4e-4, tol_pitch=8e-4, outer=2, inner=4,
                damp=0.8, span=8.0):
    """measure(ankle_R, shin_R) → (gap_m, pitch_m).  반환: (ankle_R, shin_R, log)"""
    a, s = float(ankle0), float(shin0)
    log = []

    def clamp(v, base):
        return max(base - span, min(base + span, v))

    for o in range(outer):
        for _ in range(inner):                     # ① shin → 발 높이
            ds, g0 = _secant(lambda t: measure(a, t)[0], s, 1.0, damp)
            log.append(dict(outer=o, var="shin", gap_mm=round(g0 * 1000, 2), step=round(ds, 3),
                            shin_R=round(clamp(s + ds, shin0), 3)))
            if abs(g0) < tol_gap:
                break
            s = clamp(s + ds, shin0)
        for _ in range(inner):                     # ② ankle → 발바닥 평면
            da, p0 = _secant(lambda t: measure(t, s)[1], a, 1.0, damp)
            log.append(dict(outer=o, var="ankle", pitch_mm=round(p0 * 1000, 2), step=round(da, 3),
                            ankle_R=round(clamp(a + da, ankle0), 3)))
            if abs(p0) < tol_pitch:
                break
            a = clamp(a + da, ankle0)
        g, p = measure(a, s)
        if abs(g) < tol_gap and abs(p) < tol_pitch:
            break
    g, p = measure(a, s)
    log.append(dict(final=True, gap_mm=round(g * 1000, 2), pitch_mm=round(p * 1000, 2),
                    ankle_R=round(a, 3), shin_R=round(s, 3)))
    return a, s, log
