"""gear_qc — 복장(쇼츠·비니)이 몸을 뚫거나 떠 있는지 수치로 잰다.

    python3 gear_qc_lib.py 는 순수 함수만; Blender 안에서는 `report(char_obj, arm)`.

지표
  penetration : 쇼츠 정점 → 몸 표면 최근접 거리. 표면 **안쪽**(법선 반대)이면 음수.
                -0.05cm 보다 깊이 들어간 정점 수 = 관통 건수
  gap         : 표면 바깥으로 얼마나 떠 있는지(cm). 1.2cm 초과는 '뜬 것'으로 센다
  beanie_gap  : 비니 안쪽 면과 두부 표면의 최소 거리(음수면 두부가 비니를 뚫음)
"""
import math


def summarize(distances, tol_pen=0.05, tol_gap=1.2):
    """거리 리스트(음수=관통) → 요약 dict."""
    if not distances:
        return dict(n=0, min=0.0, max=0.0, pen=0, gap=0, mean=0.0)
    pen = sum(1 for d in distances if d < -tol_pen)
    gap = sum(1 for d in distances if d > tol_gap)
    return dict(n=len(distances), min=round(min(distances), 3), max=round(max(distances), 3),
                pen=pen, gap=gap, mean=round(sum(distances) / len(distances), 3))
