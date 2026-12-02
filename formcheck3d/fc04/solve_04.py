"""solve_04 — 04번 bench_press **A(엉덩이 뜸) / B(5점 접지)** 를 공용 모듈만으로 푼다.

    python3 solve_04.py [--probe]

  ① 기구: 플랫 벤치(450) + 랙 + 올림픽 바 60 kg — `equipment.BenchPressStation`
  ② 포즈: `balance.SupineGeometry.place` (root 회전 FK → 패드·바닥 5점 접지 → 다리 폐쇄식)
  ③ 손: `prop_ik.arm_solve_world` + `grip.twist_hand` (바 그립점 고정점 반복)
  ④ 렌더 전 QC: `qc.evaluate`(기존 물리·해부·ROM) + `com_validator.bench_checks`(5점 접지)
  ⑤ A/B 단일변수 게이트: 둔근 접지·요추 아치만 벌어지고 바·그립·발·머리는 그대로
  ⑥ `specs_04.json`(렌더 입력) · `_qc04.jsonl`

★ 손으로 각도를 고치지 않는다. 값이 마음에 안 들면 (아치·발 위치·바 위치)를 고치고 다시 푼다.
"""
from __future__ import annotations

import os
# --- 경로 해석: 저장소를 어디에 두어도 동작한다 (FC_OUT · FC_BLEND · BLENDER · FC_XLIBS 로 덮어쓰기)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # formcheck3d/
_OUT = os.environ.get("FC_OUT", "/workspace/downloads")   # 카드·시트 출력 위치
_BLENDER = os.environ.get("BLENDER", "/workspace/tools/blender-4.5.17-linux-x64/blender")
_XLIBS = os.environ.get("FC_XLIBS", "/workspace/tools/lib/usr/lib/x86_64-linux-gnu") + ":"
import json
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(_ROOT, "shared"), os.path.join(_ROOT, "fc01")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skeleton as SK     # noqa: E402
import spine as SP        # noqa: E402
import eval04 as E        # noqa: E402


def ab_gate(a, b):
    """A/B 단일변수 게이트 — 다른 것은 둔근 접지와 요추 아치뿐이어야 한다."""
    out = []
    ga, gb = a["contacts"]["gaps_mm"], b["contacts"]["gaps_mm"]
    d = ga["glute"] - gb["glute"]
    out.append(dict(name="A/B 둔근 접지 차", value=round(d, 1), limit=">= 30", unit="mm",
                    level="PASS" if d >= 30 else "FAIL", ok=d >= 30))
    bow_a = abs(a["spine"]["bow_mm"])
    bow_b = abs(b["spine"]["bow_mm"])
    out.append(dict(name="A/B 요추 아치 차", value=round(bow_a - bow_b, 1), limit=">= 5", unit="mm",
                    level="PASS" if bow_a - bow_b >= 5 else "FAIL", ok=bow_a - bow_b >= 5))
    controls = [
        ("바 축 위치(x,y,z)", a["spec"]["bar_y_m"], b["spec"]["bar_y_m"], 0.0, "mm"),
        ("바 축 높이", a["spec"]["bar_z_m"] * 1000, b["spec"]["bar_z_m"] * 1000, 0.0, "mm"),
        ("그립 폭", a["spec"]["grip_width_mm"], b["spec"]["grip_width_mm"], 0.0, "mm"),
        ("좌발 접지", ga["left_foot"], gb["left_foot"], 0.5, "mm"),
        ("우발 접지", ga["right_foot"], gb["right_foot"], 0.5, "mm"),
        ("머리 접지", ga["head"], gb["head"], 0.5, "mm"),
        ("상배부 접지", ga["upper_back"], gb["upper_back"], 1.5, "mm"),
        ("그립 접촉(모델)", a["grip"]["Left"]["grip_contact_mm"], b["grip"]["Left"]["grip_contact_mm"], 0.5, "mm"),
        ("손목 트위스트", a["spec"]["twist"]["Left"], b["spec"]["twist"]["Left"], 0.5, "°"),
    ]
    for name, va, vb, tol, unit in controls:
        dif = float(va) - float(vb)
        ok = abs(dif) <= tol
        out.append(dict(name="A/B 통제 " + name, value=round(dif, 2), limit="±%g" % tol, unit=unit,
                        level="PASS" if ok else "FAIL", ok=ok))
    # 결과적으로 달라지는 것(설계 변수의 물리적 귀결)은 INFO 로 남긴다
    out.append(dict(name="고관절 높이 차(둔근 들림의 결과)", value=round(
        a["hips"]["hip_above_pad_mm"] - b["hips"]["hip_above_pad_mm"], 1), limit="—", unit="mm",
        level="INFO", ok=True))
    out.append(dict(name="무릎 굴곡 차(발 고정의 결과)", value=round(
        a["knee_flexion"] - b["knee_flexion"], 1), limit="—", unit="°",
        level="INFO", ok=True))
    return out


def main():
    sk = SK.load()
    geo = E.geometry()
    out, qcs = {}, {}
    for v in ("B", "A"):
        st = E.station()
        spec = E.build(sk, v, st, geo)
        res = E.evaluate(sk, spec, st, geo)
        out[f"04{v}"] = res["spec"]
        qcs[v] = dict(variant=f"04{v}", profile=spec["profile"], spec=res["spec"],
                      contacts=res["contacts"], spine=res["geo"]["spine"],
                      grip=res["grip"], grip_diag=res["grip_diag"],
                      hips=dict(hip_above_pad_mm=round(res["geo"]["hip_above_pad_mm"], 1),
                                hip_height_mm=round(res["geo"]["hip_height_mm"], 1)),
                      knee_flexion=round(res["geo"]["knee_flexion"], 2),
                      hip_flexion=round(res["geo"]["hip_flexion"], 2),
                      com=dict(ap_mm=round(res["geo"]["com_ap_mm"], 1),
                               margin_mm=round(res["geo"]["margin_mm"], 1),
                               mass_kg=round(res["geo"]["mass"], 1)),
                      verdict=res["qc"]["verdict"], fails=res["qc"]["fails"],
                      warnings=res["qc"]["warnings"], checks=res["qc"]["checks"],
                      metrics=res["qc"]["metrics"])
        print(E.summary(res))
        for c in res["qc"]["checks"]:
            if c["level"] != "PASS":
                print("    %-4s %-36s %10s  %s" % (c["level"], c["name"], c["value"], c["limit"]))
    gates = ab_gate(qcs["A"], qcs["B"])
    for c in gates:
        print("  A/B %-4s %-30s %8s %s" % (c["level"], c["name"], c["value"], c["limit"]))
    qcs["ab_gate"] = gates

    with open(os.path.join(HERE, "specs_04.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(HERE, "_qc04.jsonl"), "w") as f:
        for k, v in qcs.items():
            if isinstance(v, dict):
                f.write(json.dumps(dict(v, key=k), ensure_ascii=False, default=str) + "\n")
            else:
                f.write(json.dumps({k: v}, ensure_ascii=False, default=str) + "\n")
    print("WROTE specs_04.json · _qc04.jsonl")


if __name__ == "__main__":
    main()
