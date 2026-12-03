"""upper_back_partition — 등 한 판(광배·승모 중하·능형·회전근개)의 **배타 분할** 규칙.

`build_upper_muscles.py` 가 char1 의 정점에 이 규칙을 적용해 4개 마스크를 만든다.
Blender 없이 도는 순수 numpy 라서, `pytest` 가 "네 그룹이 같은 정점을 두 번 덮지 않는가"를
**기계로** 검사할 수 있다(마스크 겹침 띠는 눈으로만 잡으면 다시 생긴다).

## 규칙 (2026-12-03 2차)

    견갑대  1.295 ≤ z < 1.398 : 안→밖  RHOMBOIDS(x<0.048) → TRAPS_MID_LOW(x<0.115) → ROTATOR_CUFF
    그 아래  1.075 ≤ z < 1.295 : 내측 삼각형(하부 승모)은 TRAPS_MID_LOW, 나머지 가쪽은 LATS

내측 삼각형의 폭은 12흉추(1.16)에서 1.2 cm, 견갑극(1.295)에서 9 cm 로 벌어진다 — 하부 승모가
정중선에서 견갑극으로 올라가는 실제 주행을 따른다. 그 아래(요추)는 광배가 정중선까지 온다.

## 무엇을 '등'으로 보는가

- 뒤쪽 면(법선 y > 0.12) · 몸통(y > 0.02) · |x| 0.006~0.19 · z 1.075~1.398
- 위팔뼈가 움직이는 면(arm_w ≥ 0.35)과 삼각근 캡(어깨 관절 반경 12 cm)은 등 근육면이 아니다.
"""
from __future__ import annotations

import numpy as np

BACK_GROUPS = ("LATS", "TRAPS_MID_LOW", "RHOMBOIDS", "ROTATOR_CUFF")

Z_BOT, Z_BAND, Z_TOP = 1.075, 1.295, 1.398
X_TOP, X_RHOMB, X_CUFF = 0.19, 0.048, 0.115
Z_TRAP_BASE = 1.16          # 하부 승모 삼각형이 시작하는 높이(12흉추)
X_TRAP_TIP = 0.09           # 견갑극 높이에서의 폭
CAP_SOFT = 0.120            # 삼각근 캡 반경(m)
ARM_MAX = 0.35


def partition(P, N, arm_w, rel):
    """정점 좌표(왼쪽 기준으로 접은) → {그룹: bool 배열} 4개. 서로 겹치지 않는다.

    P   : (n,3) 접은 좌표 (x ≥ 0 이 왼쪽)
    N   : (n,3) 접은 법선
    arm_w : (n,) 상완(위팔뼈) 가중치
    rel : (n,3) 어깨 관절 → 정점 벡터 (삼각근 캡 판정)
    """
    x, z = P[:, 0], P[:, 2]
    back = (N[:, 1] > 0.12) & (P[:, 1] > 0.02) & (x > 0.006) & (x < X_TOP) \
        & (z > Z_BOT) & (z < Z_TOP) & (arm_w < ARM_MAX) & (np.linalg.norm(rel, axis=1) > CAP_SOFT)
    band = back & (z >= Z_BAND)
    low = back & (z < Z_BAND)
    # 하부 승모 내측 삼각형 — 12흉추에서 정중선(폭 0)이고 견갑극에서 X_TRAP_TIP 로 벌어진다.
    x_trap = 0.012 + np.clip((z - Z_TRAP_BASE) / (Z_BAND - Z_TRAP_BASE), 0.0, 1.0) * (X_TRAP_TIP - 0.012)
    return {
        "RHOMBOIDS": band & (x < X_RHOMB),
        "TRAPS_MID_LOW": (band & (x >= X_RHOMB) & (x < X_CUFF))
                         | (low & (z >= Z_TRAP_BASE) & (x < x_trap)),
        "ROTATOR_CUFF": band & (x >= X_CUFF),
        "LATS": low & (x >= x_trap) & (x > 0.026),
    }
