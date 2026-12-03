"""solve_05b — 05번 오버헤드 프레스 **하단(랙) + 상단(락아웃/head-through)** 스펙.

    python3 solve_05b.py          → specs_05b.json

A/B 는 척추 프로파일(갈비 들림 / 갈비 내림)만 다르고, 그립·발·바 무게·카메라가 같다.

## 하단(랙) — 왜 v1 을 고쳤나
v1 은 `arm_flex 38 · elbow 156` 이라 **전완이 194°**(정강이 기준 수직 180° 를 넘어 뒤로 젖음)로
얼굴 쪽으로 넘어갔다: 바가 손목 위 7 cm(주먹 중심)에 놓이므로 바가 코 높이(y −7 cm)에 걸렸다.
랙 자세는 **전완이 수직(≈180°)이고 바가 앞어깨 위, 턱 아래**여야 한다.
→ 위팔을 조금만 앞으로(flex 22°) 두고 팔꿈치를 몸통 가까이 내린 뒤 전완을 세운다.

## 상단(락아웃/head-through)
- 팔은 머리 위로 수직: arm_flex 172°, elbow 6°(거의 폄).
- 바는 **중족부 위 수직선** — 어깨(뒤 2 cm)에서 수직으로 올라가므로 바 y ≈ +2 cm.
- head-through: 바가 이마를 지난 뒤 머리를 바 **아래·앞**으로 넣는다 → 머리 굴곡(앞으로) + 목.
- 갈비: A 는 요추 신전으로 갈비가 들리고, B 는 갈비 내림(중립).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/specs_05b.json"

BASE = dict(
    hip=6.0, shin=6.0, head=-2.0,
    arm_flex=22.0, arm_abd=8.0, elbow=158.0, wrist=0.0,
    ankle=0.0, toe=0.0, pelvis=0.0, leg_out=6.0, shin_out=0.0, foot_yaw=6.0,
    fingers="bar_grip", palm=[0.0, 0.62, -0.78],
    support_mode="dual_foot", body_mass_kg=75.0,
    bar_kind="olympic", plates_kg=[10.0], bar_mode="hold",
)

BOTTOM = dict(arm_flex=22.0, arm_abd=8.0, elbow=158.0, head=-2.0, wrist=0.0)
TOP = dict(arm_flex=172.0, arm_abd=9.0, elbow=6.0, head=-6.0, wrist=-6.0)


def spec(phase, torso, profile, tag, hl, **over):
    s = dict(BASE)
    s.update(BOTTOM if phase == "bottom" else TOP)
    s.update(over)
    s.update(torso=torso, profile=profile, id=tag, variant=tag[-1],
             exercise="overhead_press", phase=phase, hl=hl)
    return s


def build():
    out = {}
    for phase, torso, prof in (("bottom", 4.0, "neutral"), ("top", 2.0, "neutral")):
        for key, lbl, hl in (("A", "RIBS FLARED",
                              {"red": ["ERECTOR_SPINAE", "CORE"], "green": []}),
                             ("B", "RIBS DOWN",
                              {"red": [], "green": ["DELT_ANT", "DELT_LAT", "TRICEPS"]})):
            # A: 요추 신전(갈비 들림) / B: 중립(갈비 내림). 몸통 기울기는 두 변형이 같다.
            p = ("lumbar_extended" if key == "A" else prof) if phase == "bottom" else \
                ("lumbar_extended" if key == "A" else "neutral")
            t = torso + (0.0 if key == "B" else 0.0)
            tag = f"05{phase[0].upper()}{key}"
            out[f"05{key}_{phase}"] = spec(phase, t, p, tag, hl)
    return out


if __name__ == "__main__":
    specs = build()
    json.dump(specs, open(OUT, "w"), ensure_ascii=False, indent=1)
    print("WROTE", OUT, list(specs))
    for k, v in specs.items():
        print(" ", k, v["phase"], v["profile"], "flex", v["arm_flex"], "elbow", v["elbow"], "head", v["head"])
