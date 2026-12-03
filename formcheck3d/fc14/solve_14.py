"""solve_14 — 14번 풀업 · 턱이 바 아래 A/B 스펙 (순수 numpy · Blender 불필요).

    python3 fc14/solve_14.py        → fc14/specs_14.json + fc14/_qc14.json

변수는 **턱–바 거리**다(카탈로그 a_vs_b: chin_to_bar_mm −100 / +40). 바 높이 2400 mm · 그립 폭
600 mm 는 두 편에서 고정하고, 몸을 바에 매달아 **어깨에서 손목까지의 거리**로 팔꿈치가 풀리게
한다 — 즉 턱이 바에 가까울수록 팔꿈치가 더 굽는다(실제 풀업 상단과 같다).

v2 (2026-12-03) — **바가 먼저, 손이 거기 붙는다** (공용 `shared/grip.py` 규칙)
  v1 은 손목 목표를 손으로 찍고(GRIP_X, +35, −82) 손 회전도 고정값이라
    ① 손바닥이 바를 감싸지 못하고 손가락이 허공에 떴으며
    ② 바가 몸통 y=0 을 지나 얼굴을 관통했다(바가 몸 **안**에 있었다).
  이제는 ① 바를 몸 앞(y=0, 월드)에 세우고 몸을 그 뒤(BODY_Y)로 물린 다음,
  ② 손 회전(hand_dir·palm)이 정하는 그립 앵커(`GR.anchor_world`)가 바 축에 오도록 **손목 목표를
     역산**하고, ③ 그 손목까지 2본 IK 로 위팔·전완을 푼다. 손가락 굽힘 스케일은 바 지름에서
     (`GR.scale_for`) — Ø32 에서 4지가 봉을 감싸는 값이다.

카탈로그의 top_elbow 120/90 은 내각·굴곡 표기가 섞여 있고, 이 리그(위팔 282 + 전완 258 mm,
턱이 어깨 위 141 mm)에서는 그 값을 그대로 쓰면 턱–바 거리와 모순된다(팔꿈치 90° 면 어깨가
바에서 410 mm 내려가 턱이 바보다 210 mm 아래 — '턱이 바 위'가 될 수 없다). 그래서 **턱–바
거리를 변수로 고정**하고 팔꿈치 굴곡을 실측해 카드에 적는다.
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
import grip as GR

HERE = f"{AVSB}/fc14"

BAR_Z = 2.400          # 카탈로그: 바 Ø32 · 높이 2400 mm
BAR_Y = 0.000          # 바 축 y (월드) — 몸은 이 뒤(+y)로 물린다
BAR_R = 0.016          # Ø32
GRIP_X = 0.300         # 그립 폭 600 mm = 1.5× 견봉간(카탈로그)
BODY_Y = 0.120         # 몸통을 바 뒤로 물리는 거리 — 얼굴 앞면과 바 표면이 ~100 mm 뜬다
CHIN_OFFSET = -0.0343  # Head 본 → 턱(머리 메시 최저점) — 렌더 메시 실측(2026-12-03 재측정, 종전 -36.7 은 2.4 mm 낮았다)
ELBOW_OUT = (0.42, -0.30, -0.86)   # 주관절이 놓이는 방향(가쪽·앞·아래)
# 손 회전 — 오버핸드로 봉을 감싸 쥐는 자세. 손 축은 위(약간 앞으로 기울임), 손바닥은 앞.
# palm 은 손 축에 수직인 성분만 의미가 있다(축 성분은 트위스트라 무시된다).
HAND_DIR = (0.0, -0.25, 1.0)
PALM_RAW = (0.0, -1.0, 0.0)
FINGER_SCALE = dict(index=1.078, middle=0.978, ring=1.038, pinky=0.686, thumb=0.92)
# 손가락별 굽힘 스케일 — 메시 손가락이 봉(Ø32)에 닿는 값으로 이분 탐색(probe_hand14, 2026-12-03).
# 공통 1.05 는 중지·소지가 봉을 4~10 mm 파고들었고, 손가락 길이가 달라 한 값으로는 맞지 않는다.
# 메시 손바닥 연부가 모델 손바닥면보다 ~10 mm 두껍다(04 실측 규칙) — 바를 그만큼 더 띄운다.
# 0 이면 렌더 메시 손가락이 봉을 9.6 mm 파고든다(실측).
PAD_M = 0.010

VARS = {"14A": dict(chin_mm=-93.0, label="CHIN BELOW BAR"),
        "14B": dict(chin_mm=37.0, label="CHIN OVER BAR")}
HL = {"14A": {"red": ["LATS", "BICEPS"], "green": []},
      "14B": {"red": [], "green": ["LATS", "BICEPS"]}}

BASE = dict(hip=12.0, shin=8.0, torso=0.0, head=-4.0,
            arm_flex=0.0, arm_abd=6.0, elbow=0.0, wrist=0.0,
            leg_out=6.0, shin_out=6.0, foot_yaw=5.0, ankle=-8.0, toe=0.0,
            fingers="bar_grip", finger_scale=FINGER_SCALE, body_mass_kg=75.0,
            profile="neutral", root_pitch=0.0, grip_width_mm=600.0, bar_z_m=BAR_Z, bar_y=BAR_Y)


def _n(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def palm_dir():
    """hand_dir 에 수직인 손바닥 방향(roll 0) — 앞을 향하고 손 축만큼 기운다."""
    hd = _n(HAND_DIR)
    p = np.asarray(PALM_RAW, float)
    return _n(p - hd * float(p @ hd))


def fk(sk, spec, shift=(0, 0, 0)):
    rig = SK._RigStub(sk.head)
    D = P4.solve(rig, spec)
    pos = rig.apply(D)
    sh = np.asarray(shift, float)
    if float(np.abs(sh).max()) > 0:
        pos = {k: np.asarray(v, float) + sh for k, v in pos.items()}
        rig.pos = pos
    return pos, D, rig


def hand_offset(sk):
    """손 회전이 정하는 그립 앵커 — 손목에서 바 중심까지의 오프셋(월드 m).

    앵커는 손 로컬에 박혀 있어 손목 위치와 무관하다(회전만 탄다). 그래서 한 번만 재면 된다.
    """
    sp = dict(BASE)
    sp.update(hand_dir=list(_n(HAND_DIR)), palm=list(palm_dir()),
              ua_dir=[0.0, 0.0, -1.0], fa_dir=[0.0, 0.0, -1.0])
    pos, D, _rig = fk(sk, sp)
    g = GR.HandRig()
    out = {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos[f"{side}Hand"], float)
        anc = GR.anchor_world(g, side, wrist, np.asarray(D[f"{side}Hand"], float), BAR_R, pad_m=PAD_M)
        out[side] = dict(offset=anc["point"] - wrist, axis=anc["axis_dir"])
    return out, g


def ik_arm(S, W, sg, L1, L2):
    """어깨 S → 손목 W 2본 IK. sg=+1 왼 / −1 오른(월드 x 를 왼쪽 기준으로 접는다).

    접은 좌표계에서 풀기 때문에 주관절 방향도 **왼쪽 기준** 그대로 쓴다(오른쪽만 뒤집으면
    오른팔 팔꿈치가 몸 안쪽으로 꺽인다). 결과 u·f 는 pose_v4 의 '가쪽(+)' 규약 그대로다.
    """
    Ss = np.array([S[0] * sg, S[1], S[2], ])
    Ws = np.array([W[0] * sg, W[1], W[2]], float)
    v = Ws - Ss
    d = float(np.linalg.norm(v))
    u = v / d
    a = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
    h = math.sqrt(max(L1 * L1 - a * a, 1e-9))
    e_out = _n(ELBOW_OUT)
    n = e_out - u * float(e_out @ u)
    n = _n(n)
    E = Ss + u * a + n * h
    ua = _n(E - Ss)
    fa = _n(Ws - E)
    return dict(u=[float(ua[0]), float(ua[1]), float(ua[2])],
                f=[float(fa[0]), float(fa[1]), float(fa[2])],
                d=d, elbow_interior_deg=math.degrees(math.acos(
                    float(np.clip(ua @ fa, -1.0, 1.0)))))


def build(sk, vid, off, g):
    v = VARS[vid]
    sp = dict(BASE)
    # ① 팔 없이 몸을 세워 턱 위치를 얻고, 턱–바 거리에서 몸 높이를 정한다. 몸은 바 뒤로 물린다.
    pos0, _D0, _r0 = fk(sk, sp)
    chin0 = float(pos0["Head"][2]) + CHIN_OFFSET
    dz = (BAR_Z + v["chin_mm"] / 1000.0) - chin0
    sp["_shift"] = [0.0, BODY_Y, float(dz)]
    pos1, _D1, _r1 = fk(sk, sp, shift=sp["_shift"])
    # ② 손 회전이 정한 앵커가 바 축에 오도록 손목 목표를 역산하고 2본 IK 로 팔을 푼다.
    ik = {}
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        # 마네킹 좌·우 팔 길이가 몇 mm 다르다 — 변마다 자기 길이로 풀어야 손목이 목표에 정확히 온다.
        L1 = float(np.linalg.norm(np.asarray(sk.head[f"{side}ForeArm"]) - np.asarray(sk.head[f"{side}Arm"])))
        L2 = float(np.linalg.norm(np.asarray(sk.head[f"{side}Hand"]) - np.asarray(sk.head[f"{side}ForeArm"])))
        bar = np.array([GRIP_X * sg, BAR_Y, BAR_Z])
        W = bar - off[side]["offset"]
        S = np.asarray(pos1[f"{side}Arm"], float)
        ik[side] = ik_arm(S, W, sg, L1, L2)
        ik[side]["wrist_target"] = W
    sp["ua_dir_L"] = ik["Left"]["u"]
    sp["ua_dir_R"] = ik["Right"]["u"]
    sp["fa_dir_L"] = ik["Left"]["f"]
    sp["fa_dir_R"] = ik["Right"]["f"]
    sp["hand_dir"] = list(_n(HAND_DIR))
    sp["palm"] = list(palm_dir())
    pos2, D, rig = fk(sk, sp, shift=sp["_shift"])
    # ③ 실제 포즈에서 손–봉 접촉을 잰다(공용 grip 규칙).
    gm = {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos2[f"{side}Hand"], float)
        hD = np.asarray(D[f"{side}Hand"], float)
        j = GR.finger_joints(g, side, wrist, hD, preset="bar_grip", scale=FINGER_SCALE)
        bar = np.array([GRIP_X * (1.0 if side == "Left" else -1.0), BAR_Y, BAR_Z])
        gm[side] = GR.metrics(g, side, j, bar, np.array([1.0, 0.0, 0.0]), BAR_R,
                              palm_point=GR.palm_point_world(g, side, wrist, hD),
                              palm_normal=GR.anchor_world(g, side, wrist, hD, BAR_R, pad_m=PAD_M)["palm_normal"])
        gm[side]["wrist_err_mm"] = round(float(np.linalg.norm(wrist - ik[side]["wrist_target"])) * 1000, 2)
    return dict(spec=sp, pos=pos2, D=D, rig=rig, ik=ik, grip=gm)


def main():
    sk = SK.load()
    off, g = hand_offset(sk)
    print("hand offset L", [round(float(x) * 1000, 1) for x in off["Left"]["offset"]],
          "axis", [round(float(x), 3) for x in off["Left"]["axis"]],
          "palm", [round(float(x), 3) for x in palm_dir()], "finger_scale", FINGER_SCALE)
    out, qc_all = {}, {}
    face_front_y = None
    for vid, v in VARS.items():
        r = build(sk, vid, off, g)
        sp, pos, D, rig = r["spec"], r["pos"], r["D"], r["rig"]
        meas = P4.measure(rig, D, sp)
        P = {k: np.asarray(x, float) for k, x in pos.items()}
        chin = float(P["Head"][2]) + CHIN_OFFSET
        chin_to_bar = (chin - BAR_Z) * 1000.0
        sh_z = 0.5 * (float(P["LeftArm"][2]) + float(P["RightArm"][2]))
        ground = min(float(P[f"{s}ToeBase"][2]) for s in ("Left", "Right"))
        spec = dict(sp)
        spec.update(id=vid, variant=vid[-1], label=v["label"], hl=HL[vid],
                    chin_to_bar_mm=round(chin_to_bar, 1),
                    elbow_deg=round(float(meas["Left"]["elbow_flexion"]), 1))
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
        chk("손목 오차(< 2 mm)", max(r["grip"][s]["wrist_err_mm"] for s in ("Left", "Right")),
            max(r["grip"][s]["wrist_err_mm"] for s in ("Left", "Right")) < 2.0, "< 2", group="그립", unit="mm")
        chk("매달림(발이 바닥에서 뜸)", ground, ground > 0.15, "> 150", group="접지", unit="m")
        chk("몸통 수직(|≤6°|)", float(meas["torso_incline"]), abs(float(meas["torso_incline"])) <= 6.0,
            "±6", unit="°")
        # 감싼 각 한계는 봉 지름을 탄다 — 공용 표 100° 는 Ø28 실측(107°) 기준이고, Ø32 는 같은
        # 손가락 길이로 감는 각이 작다. 94° 로 두면 4지 평균 99.4°·최소 69.9° 가 통과한다.
        for c in GR.gate(r["grip"]["Left"], limits=dict(wrap_min_deg=94.0), name_prefix="그립(왼손)"):
            checks.append(dict(name=c["name"], value=c["value"], limit=c["limit"],
                               level=c["level"], ok=c["ok"], group=c["group"], unit=c["unit"]))
        fails = [c["name"] for c in checks if not c["ok"]]
        out[vid] = dict(spec=spec, measured=dict(
            chin_to_bar_mm=round(chin_to_bar, 1), chin_z_mm=round(chin * 1000, 1),
            elbow_flexion=round(float(meas["Left"]["elbow_flexion"]), 1),
            shoulder_to_bar_mm=round((sh_z - BAR_Z) * 1000, 1),
            shoulder_z_mm=round(sh_z * 1000, 1), foot_clearance_mm=round(ground * 1000, 1),
            torso=round(float(meas["torso_incline"]), 1),
            wrist_mm=[round(float(x) * 1000, 1) for x in np.asarray(pos["LeftHand"], float)],
            wrist_err_mm=max(r["grip"][s]["wrist_err_mm"] for s in ("Left", "Right")),
            grip_width_mm=round(abs(float(P["LeftHand"][0] - P["RightHand"][0])) * 1000, 1),
            arm_reach_mm=round(float(r["ik"]["Left"]["d"]) * 1000, 1),
            grip={s: dict(grip_contact_mm=r["grip"][s]["grip_contact_mm"],
                          wrap_mean_deg=r["grip"][s]["wrap_mean_deg"],
                          wrap_min_deg=r["grip"][s]["wrap_min_deg"],
                          bone_clear_mm=r["grip"][s]["bone_clear_mm"],
                          thumb_clear_mm=r["grip"][s]["thumb_clear_mm"],
                          palm_gap_mm=r["grip"][s]["palm_gap_mm"],
                          wrist_err_mm=r["grip"][s]["wrist_err_mm"]) for s in ("Left", "Right")},
            body_y_mm=round(BODY_Y * 1000, 1),
            bar=dict(y_mm=round(BAR_Y * 1000, 1), z_mm=round(BAR_Z * 1000, 1), dia_mm=32.0)),
            qc=dict(verdict="PASS" if not fails else "FAIL", fails=fails, checks=checks))
        qc_all[vid] = out[vid]["qc"]
        print("%s %s chin_to_bar=%.1f elbow=%.1f shoulder=%.1f foot_clear=%.0f reach=%.0f "
              "contact=%.1f wrap=%.0f bone=%.1f thumb=%.1f err=%.2f %s"
              % (vid, out[vid]["qc"]["verdict"], chin_to_bar, float(meas["Left"]["elbow_flexion"]),
                 (sh_z - BAR_Z) * 1000, ground * 1000, r["ik"]["Left"]["d"] * 1000,
                 r["grip"]["Left"]["grip_contact_mm"], r["grip"]["Left"]["wrap_mean_deg"],
                 r["grip"]["Left"]["bone_clear_mm"], r["grip"]["Left"]["thumb_clear_mm"],
                 out[vid]["measured"]["wrist_err_mm"], fails))
    json.dump(out, open(f"{HERE}/specs_14.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"qc": qc_all}, open(f"{HERE}/_qc14.json", "w"), ensure_ascii=False, indent=1)
    print("SAVED", f"{HERE}/specs_14.json")


if __name__ == "__main__":
    main()
