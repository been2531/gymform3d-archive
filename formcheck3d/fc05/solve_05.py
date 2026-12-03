"""solve_05 — 05번 overhead_press 스펙 생성 (A = RIBS FLARED / B = RIBS DOWN).

    python3 solve_05.py            # specs_05.json 생성

A/B 는 **척추 프로파일 하나만** 다르다(그립·발·무릎·바 무게·바 시작점·카메라 동일).
팔 각도는 '바를 쇄골 앞에 들고 있는 하단 자세'의 측면 실루엣을 만드는 값:
  shoulder_flex 38° · arm_abd 6° · elbow 140°(모델 평면 규약) → 손 간격 467 mm,
  손 중심 z 157 cm · 몸 앞 17 cm.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/specs_05.json"

BASE = dict(
    hip=6.0, shin=6.0, torsoEx=0.0, head=-2.0,
    arm_flex=38.0, arm_abd=6.0, elbow=140.0, wrist=0.0,
    ankle=0.0, toe=0.0, pelvis=0.0, leg_out=6.0, shin_out=0.0, foot_yaw=6.0,
    fingers="bar_grip", palm=[0.0, 0.62, -0.78],
    support_mode="dual_foot", body_mass_kg=75.0,
    bar_kind="olympic", plates_kg=[10.0], bar_mode="hold",
    sin_bar=None,
)


def spec(torso, profile, tag, hl):
    s = dict(BASE)
    s.update(torso=torso, profile=profile, id=tag, variant=tag[-1], exercise="overhead_press",
             hl=hl)
    s.pop("torsoEx", None)
    s.pop("sin_bar", None)
    return s


# A: 갈비 들림 — 요추 신전(프로파일). 몸통 기준선은 B 와 같게(torso 4°) 둔다.
A = spec(4.0, "lumbar_extended", "05A",
         {"red": ["ERECTOR_SPINAE", "CORE"], "green": []})
A_label = "RIBS FLARED"
# B: 갈비 내림 — 중립 척추, 같은 몸통 기울기.
B = spec(4.0, "neutral", "05B",
         {"red": [], "green": ["DELT_ANT", "DELT_LAT", "TRICEPS"]})   # catalog 05 B 와 같게
B_label = "RIBS DOWN"

specs = {"05A": A, "05B": B}
json.dump(specs, open(OUT, "w"), ensure_ascii=False, indent=1)
print("WROTE", OUT)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in
                      ("profile", "torso", "arm_flex", "elbow", "bar_mode", "hl")}
                  for k, v in specs.items()}, ensure_ascii=False))
