"""eval04 — 04번 bench_press(벤치프레스) **A(엉덩이 뜸) / B(5점 접지)** 포즈 평가기.

`solve_04` 가 이 모듈로 스펙을 만들고, `render04`(Blender)가 **같은 모듈**로 포즈를 적용한다.
Blender 없이 돈다(순수 numpy).

한 번 평가에 일어나는 일
  ① (몸통 아치, 척추 프로파일) → `balance.fk_supine` (pose_v4 → spine → root 회전)
  ② 벤치 패드(z=450mm)에 **5점 접지**: 둔근·상배부·머리 + 좌발·우발. `balance.SupineGeometry.place`
  ③ 바는 **환경**이다 — (y, z) 로 고정하고 `prop_ik.arm_solve_world` 로 팔을 붙인다(양손 그립).
     A/B 가 같은 바를 쓰므로 그립 폭·바 위치·손목 정렬이 자동으로 통제된다.
  ④ 합성 CoM(몸 75 kg + 바 60 kg) · 5점 지지면 · 척추 신전 · 그립 접촉을 잰다.
  ⑤ `qc.evaluate`(기존 물리·해부·ROM) + 5점 접지 항목(`com_validator.bench_checks`)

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
import math
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(_ROOT, "shared")
FC01 = os.path.join(_ROOT, "fc01")
for _p in (SHARED, FC01, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import balance as BAL          # noqa: E402
import com_validator as CV     # noqa: E402
import equipment as EQ         # noqa: E402
import finger_rig5 as F5       # noqa: E402
import grip as GR              # noqa: E402
import pad_contact as PC       # noqa: E402
import pose_bl as PB           # noqa: E402
import pose_v4 as P4           # noqa: E402
import prop_ik as IK           # noqa: E402
import qc as QC                # noqa: E402
import skeleton as SK          # noqa: E402
import spine as SP             # noqa: E402

# ---------------------------------------------------------------- 설계 상수
BODY_MASS = 75.0
BODY_HEIGHT = 1.72
PLATES = [20.0]                 # 좌우 20 kg → 바 60 kg
GRIP_WIDTH_MM = 480.0           # 양손 간격(양손 검지 사이) — A/B 통제
BENCH_Y = 0.20                  # 패드 중점 y → 패드 y[-400, 800] mm(머리 끝이 패드 헤드 쪽)
BAR_Y = 0.355                   # 바 축 y (가슴 아래쪽 = 젖꼭지 선)
BAR_Z = 0.732                   # 바 축 z — 가슴 표면 + 샤프트 반지름(렌더 메시 실측으로 보정)
ANKLE_Y = -0.36
ANKLE_X = 0.17
ROOT_PITCH = -90.0              # 앙와위
PALM = [0.0, -1.0, 0.0]          # 몸통 좌표 손바닥 목표 — 그립 모드가 정한다(grip.mode_preset)
WRIST = float(os.environ.get("FC_WRIST", "45"))   # 손목 폄(도) — 프레스 그립
GRIP_MODE = os.environ.get("FC_GRIP", "press")
PAD_M = float(os.environ.get("FC_PAD", "0.005"))  # 바를 손바닥면에서 띄우는 여유(연부 압착)
FIT_FINGERS = os.environ.get("FC_FIT", "0") == "1"  # 손가락별 굽힘 맞춤(모델 기반 — 기본 끔)
FINGERS = "press_grip"           # 손가락 프리셋(이름 또는 dict) — 프레스 그립
# 손가락별 굽힘 스케일 — **메시로 맞춘 값**(fit_grip_mesh.py, 바 28 mm).
# 같은 스케일로 굽히면 짧은 소지 끝이 바를 지나쳐 축에서 2 mm 까지 파고들었다(모델은 19 mm 뜬다고 했다).
# 목표: 각 손가락 연부가 바 표면 +1 mm. 검지 1.10 은 상한(2.6 mm 뜸 — 손가락이 짧아 그 이상 못 굽는다).
FINGER_SCALE = {"Left": {"pinky": 0.731, "ring": 1.011, "middle": 1.052, "index": 1.10, "thumb": 1.0},
                "Right": {"pinky": 0.717, "ring": 0.994, "middle": 1.061, "index": 1.10, "thumb": 1.0}}
LEG_OUT = 12.0
FOOT_YAW = 8.0

# 연부 접촉(패드 압축) — shared/pad_contact.py. 값은 렌더(render04)와 **같은 상수**를 쓴다.
PAD_BAND_MM = float(os.environ.get("FC_PAD_BAND", "47"))
PAD_PATCH_MM = float(os.environ.get("FC_PAD_PATCH", "22"))
PAD_SETTLE_MM = float(os.environ.get("FC_PAD_SETTLE", "1.0"))
PAD_CLOUD = f"{SHARED}/pad_cloud_glute.json"
_cloud = None

# 몸통 아치(도). A 는 골반을 더 들고(몸통 신전) 요추를 편다 — 둔근이 패드에서 뜬다.
DESIGN = dict(
    B=dict(torso=-1.1, profile="neutral", intent="neutral"),
    A=dict(torso=-4.2, profile="bench_arched", intent="extended"),
)

# 벤치프레스 밴드(해부) — `eval03` 의 DEADLIFT_BANDS 와 같은 자리(자세별 캘리브레이션).
BENCH_BANDS = dict(knee=[65.0, 108.0], hipflex=[0.0, 38.0], torso=[-9.0, 9.0],
                   hipback=[200.0, 460.0], below=[-40.0, 80.0], parallel=[60.0, 120.0],
                   arm_flex=[-40.0, 40.0], elbow=[60.0, 140.0], df=[70.0, 110.0],
                   shin=[70.0, 110.0])


def grip_preset(mode=None, root_pitch=None):
    """그립 모드 → (손바닥 목표 몸통좌표, 손목 폄, 손가락 프리셋). 모듈 상수로 덮어쓸 수 있다."""
    p = GR.mode_preset(mode or GRIP_MODE,
                       ROOT_PITCH if root_pitch is None else root_pitch)
    p["palm"] = list(PALM)
    p["wrist_ext_deg"] = float(WRIST)
    return p


def station(bar=None):
    """벤치 + 랙 + 바 배치(04·12 공용). 바는 **든 바**(공중)로 놓는다."""
    return EQ.BenchPressStation(bench=EQ.Bench(kind="flat_standard"),
                                rack=EQ.Rack(kind="bench_press"),
                                bar=bar or EQ.Barbell(kind="olympic", plates=list(PLATES)),
                                bench_y=BENCH_Y)


def geometry(pad_z=0.45):
    return BAL.SupineGeometry(SK.load(), pad_z=pad_z, body_mass_kg=BODY_MASS,
                              root_pitch=ROOT_PITCH, leg_out_deg=LEG_OUT)


def glute_cloud():
    """둔근 표면 점 구름(Hips 회전 기준 상대좌표) — 렌더와 같은 메시에서 뽑은 것."""
    global _cloud
    if _cloud is None:
        _cloud = np.array(json.load(open(PAD_CLOUD))["verts"], float)
    return _cloud


def soft_contact(pos, D, pad_z, **kw):
    """둔근이 패드에 눌린 뒤의 접지 — `pad_contact.predict` (순수 numpy).

    골격 접점(bench_contact_points)은 살의 두께를 모른다. 눌린 면은
    `shared/pad_contact.py` 가 만들므로, 그 예측을 접지 판정에 넣는다.
    """
    rel = glute_cloud()
    anchor = 0.5 * (np.asarray(pos["LeftUpLeg"], float) + np.asarray(pos["RightUpLeg"], float))
    q = D.get("Hips") if isinstance(D, dict) else None
    if q is None:
        P = anchor + rel
    else:
        P = anchor + np.array([PB.q_apply(q, p) for p in rel], float)
    cfg = dict(band_mm=PAD_BAND_MM, patch_mm=PAD_PATCH_MM, settle_mm=PAD_SETTLE_MM,
               spread=0.0)
    cfg.update(kw)
    return PC.predict(P, np.ones(len(P), bool), pad_z, **cfg)


# ---------------------------------------------------------------- 손
def _hand_rig():
    global _GR
    try:
        return _GR
    except NameError:
        _GR = GR.HandRig()
        return _GR


def apply_twist(D, spec, head):
    """너클 선을 바 축(X)과 평행하게 — 손목 축 둘레 트위스트만. **몸통 좌표**에서 한다.

    head: rest 본 머리 좌표(skeleton.head) — twist_hand 가 손 끝 방향을 만들 때 쓴다.
    """
    g = _hand_rig()
    out, ang = dict(D), {}
    for side in ("Left", "Right"):
        rest = g.rest_joints(side)
        mcp = rest["index"][0] - rest["pinky"][0]
        # ⚠ 손가락 본도 같이 돌려야 한다 — D 는 armature-space **절대** 회전이라,
        # 손만 트위스트하면 손가락이 제자리에 남아 손바닥이 손가락에서 떨어진다
        # (04 v1: 트위스트 158° 인데 손가락은 안 돌아 메시가 바를 파고들었다).
        out, a = IK.twist_hand(out, side, head, mcp, np.array([1.0, 0.0, 0.0]),
                               bones=F5.bone_names(side),
                               palm_target=spec.get("palm", PALM),
                               palm_rest=-g.frame(side)["N"])
        ang[side] = round(float(a), 2)
    return out, ang


def place_arms(sk, spec, station_, side_arms=("Left", "Right"), iters=40, tol_mm=0.15, damp=0.9):
    """두 손을 바 그립점에 붙인다 — 어깨 고정 2-link IK 를 **월드 목표**로(누운 자세).

    변마다 따로 푼다(`arm_flex_L/R`). 위팔·아래팔 길이가 달라(좌 281.8 / 우 286.6 mm) 공통 각도로는
    두 손을 동시에 바에 올릴 수 없다 — 평균으로 절충하면 양손이 5~6 mm씩 **바 속으로** 들어간다.
    """
    g = _hand_rig()
    sp = dict(spec)
    r_bar = station_.bar.shaft_radius_m
    grips = station_.grips(GRIP_WIDTH_MM)
    root_pitch = float(sp.get("root_pitch", ROOT_PITCH))
    diag = {}
    for side in side_arms:
        sfx = "L" if side == "Left" else "R"
        L1 = float(np.linalg.norm(sk.head[f"{side}ForeArm"] - sk.head[f"{side}Arm"]))
        L2 = float(np.linalg.norm(sk.head[f"{side}Hand"] - sk.head[f"{side}ForeArm"]))
        sol = None
        res = None
        for it in range(iters):
            pos, D, rig = BAL.fk_supine(sk, sp)
            P = {k: np.asarray(v, float) + np.asarray(sp.get("_shift", [0, 0, 0]), float)
                 for k, v in pos.items()}
            Dt, tw = apply_twist(D, sp, sk.head)
            wrist = np.asarray(P[f"{side}Hand"], float)
            anc = GR.anchor_world(g, side, wrist, np.asarray(Dt[f"{side}Hand"], float), r_bar,
                                  pad_m=PAD_M)
            err = np.asarray(grips[side], float) - anc["point"]
            res = float(np.linalg.norm(err)) * 1000.0
            if res < tol_mm:
                break
            S = np.asarray(P[f"{side}Arm"], float)
            sol = IK.arm_solve_world(S, wrist + err * damp, L1, L2, side=side, root_pitch=root_pitch)
            sp[f"arm_flex_{sfx}"] = sol["arm_flex"]
            sp[f"arm_abd_{sfx}"] = sol["arm_abd"]
            sp[f"elbow_{sfx}"] = sol["elbow"]
        diag[side] = dict(residual_mm=round(float(res or 0.0), 3), iterations=it + 1,
                          reachable=bool((sol or {}).get("reachable", True)),
                          arm_flex=round(float(sp.get(f"arm_flex_{sfx}", 0.0)), 2),
                          arm_abd=round(float(sp.get(f"arm_abd_{sfx}", 0.0)), 2),
                          elbow=round(float(sp.get(f"elbow_{sfx}", 0.0)), 2))
    sp["arm_flex"] = float(sp.get("arm_flex_L", 0.0))
    sp["arm_abd"] = float(sp.get("arm_abd_L", 0.0))
    sp["elbow"] = float(sp.get("elbow_L", 0.0))
    pos, D, rig = BAL.fk_supine(sk, sp)
    Dt, tw = apply_twist(D, sp, sk.head)
    diag["twist_deg"] = tw
    diag["residual_mm"] = max(diag[s]["residual_mm"] for s in side_arms)
    return sp, diag


def fit_grip(sk, sp, pos, D, station_):
    """양손 손가락 굽힘 스케일을 손가락별로 풀어 스펙에 담는다(`grip.fit_fingers`)."""
    g = _hand_rig()
    r_bar = station_.bar.shaft_radius_m
    grips = station_.grips(GRIP_WIDTH_MM)
    base = GR.scale_for(r_bar * 2000.0)
    out = {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos[f"{side}Hand"], float)
        hand_D = np.asarray(D[f"{side}Hand"], float)
        out[side] = GR.fit_fingers(g, side, wrist, hand_D, np.asarray(grips[side], float),
                                   np.array([1.0, 0.0, 0.0]), r_bar,
                                   preset=sp.get("fingers", "bar_grip"), base_scale=base,
                                   palm_point=GR.palm_point_world(g, side, wrist, hand_D),
                                   palm_normal=PB.q_apply(hand_D, -g.frame(side)["N"]))
    return out


def grip_metrics(sk, spec, pos, D, station_):
    """양손 그립 접촉 — `grip.metrics` (손가락 관절 모델). Blender 가 메시로 재확인한다."""
    g = _hand_rig()
    r_bar = station_.bar.shaft_radius_m
    grips = station_.grips(GRIP_WIDTH_MM)
    out, diag = {}, {}
    for side in ("Left", "Right"):
        wrist = np.asarray(pos[f"{side}Hand"], float)
        hand_D = np.asarray(D[f"{side}Hand"], float)
        scale = spec.get("finger_scale", {}).get(side) or GR.scale_for(r_bar * 2000.0)
        j = GR.finger_joints(g, side, wrist, hand_D, preset=spec.get("fingers", "bar_grip"),
                             scale=scale)
        palm_n = PB.q_apply(np.asarray(hand_D, float), -g.frame(side)["N"])
        out[side] = GR.metrics(g, side, j, np.asarray(grips[side], float), np.array([1.0, 0.0, 0.0]),
                               r_bar, palm_point=GR.palm_point_world(g, side, wrist, hand_D),
                               palm_normal=palm_n)
        anc = GR.anchor_world(g, side, wrist, hand_D, r_bar, pad_m=PAD_M)
        diag[side] = dict(residual_mm=round(float(np.linalg.norm(
            anc["point"] - np.asarray(grips[side], float))) * 1000.0, 2),
            wrist=[round(float(x), 4) for x in wrist])
    return out, diag


# ---------------------------------------------------------------- 스펙
def build(sk, variant, station_, geo, design=None):
    """한 변형의 포즈 스펙 — 몸통 아치(profile, torso)만 A/B 가 다르고 나머지는 같다."""
    key = variant[-1] if variant.startswith("04") else variant
    d = dict(DESIGN[key] if design is None else design)
    station_.bar_over_chest(float(design.get("bar_y", BAR_Y)) if design else BAR_Y,
                            float(design.get("bar_z", BAR_Z)) if design else BAR_Z)
    spec = dict(schema="pose_spec/v2", id=f"04{key}", variant=key, exercise="bench_press",
                hip=0.0, shin=90.0, torso=float(d["torso"]), head=-2.0,
                arm_flex=0.0, arm_abd=0.0, elbow=0.0, wrist=float(WRIST),
                ankle=-ROOT_PITCH, toe=0.0, pelvis=0.0,
                leg_out=LEG_OUT, shin_out=0.0, foot_yaw=FOOT_YAW,
                fingers=FINGERS, palm=list(PALM), finger_scale=FINGER_SCALE, profile=d["profile"], root_pitch=ROOT_PITCH,
                body_mass_kg=BODY_MASS, com_tol_mm=140.0, com_min_margin_mm=10.0,
                grip_width_mm=GRIP_WIDTH_MM, bar_y_m=BAR_Y, bar_z_m=BAR_Z,
                bar_kind="olympic", plates_kg=list(PLATES))
    ankles = geo.ankle_targets(ANKLE_Y, ANKLE_X)
    out = geo.place(spec, ankles, hip_y_m=0.0)
    sp = out["spec"]
    sp["_shift"] = [float(x) for x in out["shift"]]
    sp, arm = place_arms(sk, sp, station_)
    # 손이 붙은 뒤 다시 앉힌다(팔은 몸통과 독립이라 접지가 변하지 않지만 좌표를 한 번 더 확정)
    out2 = geo.place(sp, ankles, hip_y_m=0.0)
    sp = out2["spec"]
    sp["_shift"] = [float(x) for x in out2["shift"]]
    sp["arm"] = arm
    pos, D, rig = BAL.fk_supine(sk, sp)
    D, tw = apply_twist(D, sp, sk.head)
    pos = rig.apply(D)
    P = {k: np.asarray(v, float) + np.asarray(sp["_shift"], float) for k, v in pos.items()}
    # 손가락 굽힘을 **바 지름·손가락 길이에 맞춰** 손가락별로 맞춘다(짧은 소지가 바를 뚫는 결함)
    if FIT_FINGERS:
        sp["finger_scale"] = fit_grip(sk, sp, P, D, station_)
    gripm, gripd = grip_metrics(sk, sp, P, D, station_)
    sp["grip"] = {s: {k: v for k, v in gripm[s].items()} for s in ("Left", "Right")}
    sp["grip_diag"] = gripd
    sp["twist"] = tw
    return sp


def evaluate(sk, spec, station_, geo=None):
    """한 변형을 끝까지 평가 — `LegGeometry.evaluate` 호환 키 + 5점 접지 + QC."""
    geo = geo or geometry()
    bar = station_.bar
    station_.bar_over_chest(float(spec.get("bar_y_m", BAR_Y)), float(spec.get("bar_z_m", BAR_Z)))
    ankles = geo.ankle_targets(ANKLE_Y, ANKLE_X)
    sp = dict(spec)
    sp.setdefault("_shift", [0.0, 0.0, 0.0])
    g = geo.evaluate(sp, ankles, bar=bar, station=station_, hip_y_m=0.0)
    sp = g["spec"]
    pos = g["pos"]
    # ★ 손목 트위스트를 **QC 에도** 적용한다 — 렌더와 같은 손이어야 수치가 화면과 맞는다.
    D, tw = apply_twist(g["D"], sp, sk.head)
    sp["twist"] = tw
    gripm, gripd = grip_metrics(sk, sp, pos, D, station_)
    contacts = g["contacts"]
    # ── 연부 접촉 — 둔근은 살이 눌려 패드에 닿는다(pad_contact 예측). 골격 접점 수치와 함께 남긴다.
    soft = soft_contact(pos, D, float(station_.pad_z_m))
    contacts_skel = contacts
    contacts = dict(contacts)
    contacts["gaps_mm"] = dict(contacts["gaps_mm"])
    contacts["gaps_mm"]["glute"] = soft["gap_after_mm"]
    contacts["gaps_mm_skeletal"] = contacts_skel["gaps_mm"]
    contacts["bench_contact_mm"] = max(contacts["gaps_mm"][k]
                                       for k in ("head", "upper_back", "glute"))
    contacts["n_in_contact"] = int(sum(1 for v_ in contacts["gaps_mm"].values()
                                       if abs(v_) <= 3.0))
    contacts["pad_contact"] = soft
    prob = dict(id=sp["id"], exercise="bench_press", variant=sp["variant"],
                contact_mode="bench_5pt", depth=dict(type="hip_above_pad_mm",
                                                     value=round(geometry().sk.ankle_h["Left"], 4)),
                com_tolerance_mm=float(sp.get("com_tol_mm", 140.0)),
                com_min_margin_mm=float(sp.get("com_min_margin_mm", 10.0)),
                rom_hard=dict(knee_flexion=150.0, elbow_flexion=150.0, shoulder_flexion=175.0),
                rules={}, matrix_version="bench_04", priors_version="bench_04")
    # 프레스 그립 **방향** 검사 — 위치(wrap·contact)가 맞아도 손바닥이 바를 받치지 않으면 FAIL
    g_ = _hand_rig()
    lm = gripd["Left"]["wrist"]
    palm_n = PB.q_apply(np.asarray(D["LeftHand"], float), -g_.frame("Left")["N"])
    press = GR.press_checks(gripm["Left"], palm_n, station_.grips(GRIP_WIDTH_MM)["Left"],
                            GR.palm_point_world(g_, "Left", np.asarray(pos["LeftHand"], float),
                                                np.asarray(D["LeftHand"], float)),
                            float(sp.get("wrist", 0.0)))
    qc = QC.evaluate(prob, g, cam=dict(yaw=0.0, pitch=0.0), bands=BENCH_BANDS, bar=bar,
                     spine_meas=g["spine"], grip=gripm["Left"],
                     intent=DESIGN[sp["variant"]]["intent"],
                     extra=CV.bench_checks(contacts) + press, proj=False, task="bench")
    # 접지 항목을 게이트 맨 앞으로 (카드·시트에서 먼저 보인다)
    bench_names = {c["name"] for c in CV.bench_checks(contacts)} | {c["name"] for c in press}
    first = [c for c in qc["checks"] if c["name"] in bench_names]
    rest = [c for c in qc["checks"] if c["name"] not in bench_names]
    qc["checks"] = first + rest
    qc["fails"] = [c["name"] for c in qc["checks"] if c["level"] == "FAIL"]
    qc["warnings"] = [c["name"] for c in qc["checks"] if c["level"] == "WARN"]
    qc["verdict"] = ("FAIL" if qc["fails"] else ("WARN" if qc["warnings"] else "PASS"))
    return dict(prob=prob, spec=sp, pos=pos, D=D, geo=g, contacts=contacts, qc=qc,
                contacts_skeletal=contacts_skel,
                grip=gripm, grip_diag=gripd, bar=bar, station=station_)


# ---------------------------------------------------------------- 요약 출력
def summary(res):
    sp, q = res["spec"], res["qc"]
    c = res["contacts"]["gaps_mm"]
    gm = q["metrics"]
    return ("%s(%s) torso %+.1f head %+.1f | 4+1점 둔근 %+.1f(골격 %+.1f) 상배부 %+.1f 머리 %+.1f 발 %+.1f/%+.1f | "
            "요추 %+.1f° 궁 %.1f mm | 고관절 z %.0f (패드+%.0f) | 무릎 %.1f° | "
            "그립 %+.2f mm | CoM %+.0f 여유 %+.0f | QC %s" % (
                sp["id"], sp["profile"], sp["torso"], sp["head"],
                c["glute"], res["contacts_skeletal"]["gaps_mm"]["glute"],
                c["upper_back"], c["head"], c["left_foot"], c["right_foot"],
                gm["grip"] if False else res["geo"]["spine"]["lumbar_flex_deg"],
                res["geo"]["spine"]["bow_mm"], res["geo"]["hip_above_pad_mm"] + 450.0,
                res["geo"]["hip_above_pad_mm"], gm["knee_flexion"],
                res["grip"]["Left"]["grip_contact_mm"], gm["offset_mm"], gm["margin_mm"],
                q["verdict"]))


if __name__ == "__main__":
    sk = SK.load()
    st = station()
    geo = geometry()
    print(st.describe())
    for v in ("B", "A"):
        spec = build(sk, v, st, geo)
        res = evaluate(sk, spec, st, geo)
        print(summary(res))
        res["spec"]["grip"] = res["spec"].get("grip", {})
