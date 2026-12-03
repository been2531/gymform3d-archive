"""solve_14 — 14번 풀업 · 턱이 바 아래 A/B 스펙 (순수 numpy · Blender 불필요).

    python3 fc14/solve_14.py        → fc14/specs_14.json + fc14/_qc14.json

변수는 **턱–바 거리**다(카탈로그 a_vs_b: chin_to_bar_mm −100 / +40). 바 높이 2400 mm ·
그립 폭 600 mm 는 두 편에서 고정하고, 몸을 바에 매달아 **어깨에서 손목까지의 거리**로 팔꿈치가
풀리게 한다 — 즉 턱이 바에 가까울수록 팔꿈치가 더 굽는다(실제 풀업 상단과 같다).

팔 사슬은 2본 IK(어깨·주관절·손목)로 푼다. 방향은 pose_v4 의 `ua_dir`/`fa_dir`/`hand_dir`
(몸통 좌표 단위벡터 · x 는 가쪽(+) 규약)로 넣는다.

카탈로그의 top_elbow 120/90 은 내각·굴곡 표기가 섞여 있고, 이 리그(위팔 282 + 전완 258 mm,
턱이 어깨 위 141 mm)에서는 그 값을 그대로 쓰면 턱–바 거리와 모순된다(팔꿈치 90° 면 어깨가
바에서 410 mm 내려가 턱이 바보다 210 mm 아래 — '턱이 바 위'가 될 수 없다). 그래서 **턱–바
거리를 변수로 고정**하고 팔꿈치 굴곡을 실측해 카드에 적는다(solve 결과 131° / 152°, 내각 49/28°).
"""
import json
import math
import os
import sys

import numpy as np

AVSB = "/workspace/work/avsb"
sys.path.insert(0, f"{AVSB}/shared")
sys.path.insert(0, f"{AVSB}/fc01")

import pose_v4 as P4
import qc as QC
import skeleton as SK

HERE = f"{AVSB}/fc14"

BAR_Z = 2.400          # 카탈로그: 바 Ø32 · 높이 2400 mm
BAR_Y = 0.000          # 바 축 y (실린더 중심) — 손목은 바 뒤 +y 로 선다
GRIP_X = 0.300         # 그립 폭 600 mm = 1.5× 견봉간(카탈로그)
WRIST_DROP = 0.082     # 손목은 바 아래 82 mm — 손바닥 살이 바 표면에 닿고 손가락이 감싼다(메시 실측)
CHIN_OFFSET = -0.0367  # Head 본 → 턱(머리 최저점) — 메시 실측
ELBOW_OUT = (0.42, -0.30, -0.86)   # 주관절이 놓이는 방향(가쪽·앞·아래)

VARS = {"14A": dict(chin_mm=-95.0, label="CHIN BELOW BAR"),
        "14B": dict(chin_mm=35.0, label="CHIN OVER BAR")}
HL = {"14A": {"red": ["LATS", "BICEPS"], "green": []},
      "14B": {"red": [], "green": ["LATS", "BICEPS"]}}

BASE = dict(hip=12.0, shin=8.0, torso=0.0, head=-4.0,
            arm_flex=0.0, arm_abd=6.0, elbow=0.0, wrist=0.0,
            leg_out=6.0, shin_out=6.0, foot_yaw=5.0, ankle=-8.0, toe=0.0,
            fingers="bar_grip", finger_scale=0.95, body_mass_kg=75.0,
            profile="neutral", root_pitch=0.0, grip_width_mm=600.0, bar_z_m=BAR_Z, bar_y=BAR_Y)


def _n(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def fk(sk, spec, shift=(0, 0, 0)):
    rig = SK._RigStub(sk.head)
    D = P4.solve(rig, spec)
    pos = rig.apply(D)
    sh = np.asarray(shift, float)
    if float(np.abs(sh).max()) > 0:
        pos = {k: np.asarray(v, float) + sh for k, v in pos.items()}
        rig.pos = pos
    return pos, D, rig


def solve_arms(sk, spec):
    """어깨·손목 목표로 2본 IK → ua_dir/fa_dir/hand_dir (몸통 좌표 = 월드, root_pitch 0)."""
    pos0, _D0, _r0 = fk(sk, spec, shift=spec.get("_shift", (0, 0, 0)))
    S = np.asarray(pos0["LeftArm"], float)
    L1 = float(np.linalg.norm(np.asarray(sk.head["LeftForeArm"]) - np.asarray(sk.head["LeftArm"])))
    L2 = float(np.linalg.norm(np.asarray(sk.head["LeftHand"]) - np.asarray(sk.head["LeftForeArm"])))
    W = np.array([GRIP_X, BAR_Y + 0.035, BAR_Z - WRIST_DROP])
    out = {}
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        Ss = np.array([S[0] * sg, S[1], S[2]])
        Ws = np.array([W[0] * sg, W[1], W[2]])
        v = Ws - Ss
        d = float(np.linalg.norm(v))
        u = v / d
        a = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
        h = math.sqrt(max(L1 * L1 - a * a, 1e-9))
        e_out = _n([ELBOW_OUT[0] * sg, ELBOW_OUT[1], ELBOW_OUT[2]])
        n = e_out - u * float(e_out @ u)
        n = _n(n)
        E = Ss + u * a + n * h
        ua = _n(E - Ss)
        fa = _n(Ws - E)
        out[side] = dict(u=[float(ua[0] * sg), float(ua[1]), float(ua[2])],
                         f=[float(fa[0] * sg), float(fa[1]), float(fa[2])],
                         d=d, a=a, h=h)
    return out


def build(sk, vid):
    v = VARS[vid]
    sp = dict(BASE)
    # ① 팔 없이 몸을 세워 어깨 위치를 얻고, 턱–바 거리에서 어깨 높이를 역산한다.
    pos0, _D0, _r0 = fk(sk, sp)
    chin0 = float(pos0["Head"][2]) + CHIN_OFFSET
    dz = (BAR_Z + v["chin_mm"] / 1000.0) - chin0
    sp["_shift"] = [0.0, 0.0, float(dz)]
    pos1, _D1, _r1 = fk(sk, sp, shift=sp["_shift"])
    # ② 그 어깨에서 바 손목까지 IK
    ik = solve_arms(sk, sp)
    sp["ua_dir"] = ik["Left"]["u"]
    sp["fa_dir"] = ik["Left"]["f"]
    sp["hand_dir"] = [0.0, -0.18, 0.98]
    sp["palm"] = [0.0, -1.0, 0.12]
    pos2, D, rig = fk(sk, sp, shift=sp["_shift"])
    wrist = np.asarray(pos2["LeftHand"], float)
    return dict(spec=sp, pos=pos2, D=D, rig=rig,
                ik={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items()}
                    for k, d in ik.items()},
                wrist_mm=[round(float(x) * 1000, 1) for x in wrist],
                wrist_err_mm=round(float(np.linalg.norm(wrist - np.array([GRIP_X, BAR_Y + 0.035, BAR_Z - WRIST_DROP]))) * 1000, 1))


def main():
    sk = SK.load()
    out, qc_all = {}, {}
    for vid, v in VARS.items():
        r = build(sk, vid)
        sp, pos, D, rig = r["spec"], r["pos"], r["D"], r["rig"]
        meas = P4.measure(rig, D, sp)
        P = {k: np.asarray(x, float) for k, x in pos.items()}
        chin = float(P["Head"][2]) + CHIN_OFFSET
        chin_to_bar = (chin - BAR_Z) * 1000.0
        sh_z = 0.5 * (float(P["LeftArm"][2]) + float(P["RightArm"][2]))
        ground = min(float(P[f"{s}ToeBase"][2]) for s in ("Left", "Right"))
        spec = dict(sp)
        spec.update(id=vid, variant=vid[-1], label=v["label"], hl=HL[vid],
                    chin_to_bar_mm=round(chin_to_bar, 1), elbow_deg=round(float(meas["Left"]["elbow_flexion"]), 1))
        checks = []

        def chk(name, val, ok, limit, group="해부", unit=""):
            checks.append(dict(name=name, value=round(float(val), 1), limit=limit,
                               level="PASS" if ok else "FAIL", ok=bool(ok), group=group, unit=unit))

        lo, hi = ((-130.0, -60.0) if vid == "14A" else (15.0, 60.0))
        chk("턱–바 거리(%g~%g mm)" % (lo, hi), chin_to_bar, lo <= chin_to_bar <= hi,
            "[%g,%g]" % (lo, hi), unit="mm")
        chk("팔꿈치 굴곡(%s)" % ("115~140°" if vid == "14A" else "140~165°"),
            float(meas["Left"]["elbow_flexion"]),
            (115.0 <= float(meas["Left"]["elbow_flexion"]) <= 140.0) if vid == "14A"
            else (140.0 <= float(meas["Left"]["elbow_flexion"]) <= 165.0),
            "band", unit="°")
        chk("손목 오차(< 2 mm)", r["wrist_err_mm"], r["wrist_err_mm"] < 2.0, "< 2", group="그립", unit="mm")
        chk("매달림(발이 바닥에서 뜸)", ground, ground > 0.15, "> 150", group="접지", unit="m")
        chk("몸통 수직(|≤6°|)", float(meas["torso_incline"]), abs(float(meas["torso_incline"])) <= 6.0,
            "±6", unit="°")
        fails = [c["name"] for c in checks if not c["ok"]]
        out[vid] = dict(spec=spec, measured=dict(
            chin_to_bar_mm=round(chin_to_bar, 1), chin_z_mm=round(chin * 1000, 1),
            elbow_flexion=round(float(meas["Left"]["elbow_flexion"]), 1),
            shoulder_to_bar_mm=round((sh_z - BAR_Z) * 1000, 1),
            shoulder_z_mm=round(sh_z * 1000, 1), foot_clearance_mm=round(ground * 1000, 1),
            torso=round(float(meas["torso_incline"]), 1),
            wrist_mm=r["wrist_mm"], wrist_err_mm=r["wrist_err_mm"],
            grip_width_mm=round(abs(float(P["LeftHand"][0] - P["RightHand"][0])) * 1000, 1)),
            qc=dict(verdict="PASS" if not fails else "FAIL", fails=fails, checks=checks))
        qc_all[vid] = out[vid]["qc"]
        print("%s %s chin_to_bar=%.1f elbow=%.1f shoulder=%.1f foot_clear=%.0f err=%.2f %s"
              % (vid, out[vid]["qc"]["verdict"], chin_to_bar, float(meas["Left"]["elbow_flexion"]),
                 (sh_z - BAR_Z) * 1000, ground * 1000, r["wrist_err_mm"], fails))
    json.dump(out, open(f"{HERE}/specs_14.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"qc": qc_all}, open(f"{HERE}/_qc14.json", "w"), ensure_ascii=False, indent=1)
    print("SAVED", f"{HERE}/specs_14.json")


if __name__ == "__main__":
    main()
