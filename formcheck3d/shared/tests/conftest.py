"""공용 밸런스 IK 모듈 테스트 — `pytest work/avsb/shared/tests -q`

shared/ 모듈은 렌더 스크립트(fc01/render7.py)와 **같은** pose_v4·com_validator 를 쓴다.
그래서 테스트도 두 경로를 그대로 sys.path 에 넣고, Blender 없이 돈다.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
FC01 = os.path.join(os.path.dirname(SHARED), "fc01")
for p in (SHARED, FC01):
    if p not in sys.path:
        sys.path.insert(0, p)
