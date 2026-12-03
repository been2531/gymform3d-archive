"""balance — 제약 최적화 밸런스 IK. 각도를 **입력에서 미지수로** 바꾼다.

`HUMAN_POSE_ARCHITECTURE.md` §3.5 2단계 구현체. Blender 불필요(순수 numpy, 결정적).

    1단계(closure.py)  접지+깊이 → 넙다리·정강이 각 (닫힌 식)
    2단계(balance.py)  남은 자유도(몸통·팔·무릎-골반 배분)로 CoM 을 맞춘다

목적함수 — 과소결정 문제라 prior 없이는 해가 무한하다. 모든 항은 "문헌 밴드 밖으로 나간 정도"다.

    J = Σ w_i · p_i
      p_com        CoM AP 가 지지면 중심에서 벗어난 정도(허용폭 안이면 0)
      p_margin     지지면 경계 여유가 최소치 미만
      p_depth      깊이(골반 높이) 목표 이탈
      p_knee       무릎 굴곡 밴드        (natural_pose_priors knie_flexion_deg)
      p_hipflex    고관절 굴곡 밴드      (100~122)
      p_torso      몸통 앞숙임 밴드      (22~36)
      p_below      골반이 무릎보다 높은 정도(의자 앉기 판별식)
      p_hipback    골반이 발목보다 뒤로 간 정도
      p_parallel   정강이-몸통 평행성
      p_arms       어깨 굴곡·팔꿈치 밴드
      p_df         발목 배굴곡 요구 > 가용량        (hard barrier)
      p_knee_hard  무릎 굴곡 > 마네킹 hard limit    (hard barrier)

    가중치는 `W` 한 곳에 모은다. hard barrier 는 자세 prior 보다 5~10배 무겁다.
    → 같은 스펙이면 같은 해(시드 없음, 좌표 순서 고정, pattern search).
"""
from __future__ import annotations

import math

import numpy as np

import closure as CL
import com_validator as CV
import skeleton as SK
import spine as SP

# 렌더 파이프라인(pose_v4)의 각도 측정을 그대로 재사용한다 — 솔버와 렌더가 같은 자(ruler)를 쓴다.
try:                                  # fc01/pose_v4.py (skeleton.py 가 sys.path 에 넣어 준다)
    import pose_v4 as P4
    _measure = P4.measure
except Exception:                     # 렌더 쪽이 없으면 각도 측정 항은 건너뛴다
    _measure = None

# ---------------------------------------------------------------- 가중치
W = dict(
    com=1.0,        # mm/허용폭 단위
    margin=6.0,
    depth=1.0,
    knee=1.0,
    hipflex=0.8,
    torso=1.0,
    below=1.6,
    hipback=1.2,
    parallel=0.5,
    arms=0.5,
    df=8.0,
    knee_hard=8.0,
    hipback_hard=5.0,
    df_soft=0.6,
    anchor=0.10,     # null-space 를 prior 중심으로 되돌리는 항(과소결정 해가 밴드 끝에 달라붙는 것을 막는다)
)

# prior 기본값(밴드) — env_model 이 natural_pose_priors.json 에서 덮어쓴다
BANDS = dict(
    knee=[124.0, 136.0],
    hipflex=[100.0, 130.0],
    torso=[24.0, 38.0],
    hipback=[85.0, 150.0],
    below=[-120.0, 0.0],
    parallel=[0.0, 12.0],
    arm_flex=[35.0, 62.0],
    elbow=[8.0, 22.0],
    df=[0.0, 42.0],
    shin=[25.0, 50.0],
)
TILT_R_DEG = -2.0      # 오른발 rest 기울기 보정(실측) — level_feet 주석 참조
SCALE = dict(knee=5.0, hipflex=5.0, torso=4.0, hipback=15.0, below=10.0, parallel=6.0,
             arm_flex=8.0, elbow=6.0, df=4.0, shin=8.0, depth=15.0, knee_hard=3.0, df_hard=3.0,
             hipback_hard=10.0, margin=10.0, com=25.0)


def _band(x, lo, hi, scale):
    if x < lo:
        return ((lo - x) / scale) ** 2
    if x > hi:
        return ((x - hi) / scale) ** 2
    return 0.0


def _gt(x, hi, scale):
    return ((x - hi) / scale) ** 2 if x > hi else 0.0


def _bands_from_rules(prob):
    """natural_pose_priors → 밴드. 없는 항목은 BANDS 기본값(같은 근거)을 유지."""
    r = prob.get("rules") or {}
    b = {k: list(v) for k, v in BANDS.items()}
    m = {
        "knee": "knee_flexion_deg", "hipflex": "hip_flexion_deg", "torso": "torso_incline_deg",
        "hipback": "hip_back_mm", "below": "hip_below_knee_mm",
        "parallel": "shin_torso_parallel_deg",
    }
    for key, rk in m.items():
        rule = r.get(rk)
        if rule and "ideal" in rule:
            b[key] = [float(rule["ideal"][0]), float(rule["ideal"][1])]
    arm = r.get("arm_counterbalance")
    if arm:
        if "ideal_shoulder_flexion" in arm:
            b["arm_flex"] = [float(x) for x in arm["ideal_shoulder_flexion"]]
        if "ideal_elbow" in arm:
            b["elbow"] = [float(x) for x in arm["ideal_elbow"]]
    return b


class LegGeometry:
    """(a,b) → 관절 위치·CoM·지지면. skeleton 을 그대로 호출한다."""

    def __init__(self, sk=None, body_mass_kg=75.0):
        self.sk = sk or SK.load()
        self.body_mass_kg = body_mass_kg

    def level_feet(self, spec, iters=5, tol=0.0003):
        """오른다리만 미세 보정해 두 발바닥을 같은 평면·같은 높이에 놓는다(해석적).

        실측(렌더 메시, formcheck_rig_v5):
          · 오른 정강이가 왼쪽보다 12.6 mm 짧다 → 정강이 각(shin_R)으로 높이를 맞춘다.
          · 오른 발바닥이 왼쪽보다 발끝이 ~2° 떠 있다 → 발목 각(ankle_R)을 2° 더 플랜터플렉스.
        ankle_R 을 **상수 −2°** 로 고정하는 이유: 메시에서 매번 다시 재면 '접지 정점 선택'이 불연속이라
        뒤꿈치를 든 자세에서 어떤 반복법도 진동했고, 실측으로 오른 발목이 47.9°까지 올라가 한쪽 뒤꿈치만
        9 mm 들린 자세가 나왔다. 기울기는 리그의 고정 성질이므로 한 번 재서 상수로 둔다.
        (검산: A 에서 좌우 뒤꿈치 45.6 / 45.7 mm — tests/test_balance_ik.py 가 폐루프로 확인)
        """
        sp = dict(spec)
        base_ankle = float(spec.get("ankle", 0.0))
        base_shin = float(spec.get("shin", 0.0))
        sp["ankle_R"] = base_ankle + TILT_R_DEG
        sh = base_shin
        gap = 0.0
        for _ in range(iters):
            sp["shin_R"] = sh
            pos, D, _ = self.sk.fk(sp)
            z = {s: float(self.sk._sole_world(pos, D, s)[:, 2].min()) for s in ("Left", "Right")}
            gap = z["Right"] - z["Left"]
            if abs(gap) < tol:
                break
            sh = sh - 0.75 * math.degrees(gap / max(0.39 * abs(math.sin(math.radians(sh))), 1e-6))
            sh = max(base_shin - 6.0, min(base_shin + 6.0, sh))
        sp["shin_R"] = sh
        sp["level_gap_mm"] = round(gap * 1000, 2)
        return sp

    def evaluate(self, prob, a, b, T, af, el, ankle, head=None, load=None):
        stance = prob["stance"]
        # 시선 수평(자연스러운 시선): 머리의 월드 회전 = torso*0.90 + head 이므로 head = −0.90·torso 로 준다.
        # (구 기본값 −0.75·torso 는 몸통을 숙일수록 고개가 같이 숙어 "바닥을 보는" 자세가 됐다)
        spec = dict(hip=float(a), shin=float(b), torso=float(T),
                    head=float(head if head is not None else -0.90 * float(T)),
                    arm_flex=float(af), arm_abd=1.0, elbow=float(el), wrist=0.0,
                    ankle=float(ankle), toe=0.0, pelvis=0.0,
                    leg_out=stance["leg_out_deg"], shin_out=stance["shin_out_deg"],
                    foot_yaw=stance["foot_yaw_deg"], fingers="relaxed_open")
        spec = self.level_feet(spec)
        pos, D, rig = self.sk.fk(spec)
        ms = _measure(rig, D, spec) if _measure else None
        gpos, lift = self.sk.ground(pos, D)
        c, segs, m = self.sk.com(gpos, load=load, body_mass_kg=self.body_mass_kg)
        c_body, _segs_b, _mb = self.sk.com(gpos, body_mass_kg=self.body_mass_kg)
        sup, patches = self.sk.support(gpos, D, prob["contact_mode"])
        hull = [np.array(p) for p in sup["hull"]]
        margin = float(SK.CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
        if ms is None:                      # 각도 측정기 없이도 기하식으로 대체
            ms = {"Left": dict(knee_flexion=float(a) + float(b), hip_flexion=float(a) + float(T),
                               shin_incline=float(b)),
                  "torso_incline": float(T)}
        hip = gpos["LeftUpLeg"]; knee = gpos["LeftLeg"]; ank = gpos["LeftFoot"]
        h_btm = (hip[2] - knee[2]) * 1000.0            # +면 골반이 무릎보다 높다
        d_back = (hip[1] - ank[1]) * 1000.0            # +면 골반이 발목보다 뒤
        h_height = (hip[2] - ank[2]) * 1000.0
        out = dict(spec=spec, pos=gpos, D=D, rig=rig, com=c, com_body=c_body, segs=segs, mass=m,
                   load=load or [], com_body_ap_mm=-float(c_body[1]) * 1000.0,
                   support=sup, patches=patches, lift_mm=lift * 1000.0,                   com_ap_mm=-float(c[1]) * 1000.0, margin_mm=margin,
                   hip_back_mm=d_back, hip_height_mm=h_height,
                   hip_minus_knee_mm=h_btm,
                   knee_flexion=float(ms["Left"]["knee_flexion"]),
                   hip_flexion=float(ms["Left"]["hip_flexion"]),
                   torso=float(ms["torso_incline"]), shin=float(ms["Left"]["shin_incline"]),
                   hip=float(a), spec_torso=float(T), spec_shin=float(b),
                   shin_torso_parallel=abs(float(ms["torso_incline"]) - float(ms["Left"]["shin_incline"])),
                   support_ap=sup["ap_mm"], support_center=sup["ap_center_mm"],
                   ref_ap=ref_ap_of(sup, prob["contact_mode"]),
                   ankle_deg=float(ankle))
        return out


def ref_ap_of(sup, mode):
    """com_validator 의 reference 규약과 같은 기준점.

    dual_foot → mid_foot(=left_foot 패치의 기하 중점), forefoot → ball_center(=left_forefoot 중점).
    """
    names = ["left_forefoot", "left_foot"]
    for n in names:
        p = sup["patches"].get(n)
        if p:
            return float(p["ap_center_mm"])
    return float(sup["ap_center_mm"])


def cost(prob, g, bands=None):
    """목적함수 + 항별 기여(진단)."""
    bands = bands or _bands_from_rules(prob)
    d = prob["depth"]
    df_avail = prob["df_available_deg"] + heel_df_bonus(prob)
    com_tol = prob["com_tolerance_mm"]
    sup_w = max(20.0, g["support_ap"][1] - g["support_ap"][0])
    # CoM 을 '지지면 안이면 OK' 로 두면 허용폭 끝(±30mm)에 붙은 해가 나온다 → 그 해는 실루엣이 앉은
    # 자세로 읽힌다. 그래서 솔버 쪽 문턱은 판정 문턱(com_tolerance)의 절반 이하로 조인다(중심 정렬).
    com_dead = min(0.5 * com_tol, max(10.0, 0.12 * sup_w))
    e_com = abs(g["com_ap_mm"] - g["ref_ap"]) - com_dead
    # null-space 앵커: 모든 자유도를 밴드 중심으로 살짝 당긴다(결정성·재현성 확보)
    def _c(k):
        return 0.5 * (bands[k][0] + bands[k][1])
    anchor = (W["anchor"] * (((g["knee_flexion"] - _c("knee")) / SCALE["knee"]) ** 2
                             + ((g["hip_flexion"] - _c("hipflex")) / SCALE["hipflex"]) ** 2
                             + ((g["torso"] - _c("torso")) / SCALE["torso"]) ** 2
                             + ((g["hip_back_mm"] - _c("hipback")) / SCALE["hipback"]) ** 2
                             + ((float(g["spec"]["arm_flex"]) - _c("arm_flex")) / SCALE["arm_flex"]) ** 2
                             + ((float(g["spec"]["elbow"]) - _c("elbow")) / SCALE["elbow"]) ** 2))
    df_eff = g["shin"] - abs(float(g["spec"].get("ankle", 0.0)))
    terms = {
        "anchor": anchor,
        "com": W["com"] * ((max(0.0, e_com) / SCALE["com"]) ** 2),
        "margin": W["margin"] * ((max(0.0, prob["com_min_margin_mm"] - g["margin_mm"]) / SCALE["margin"]) ** 2),
        "depth": W["depth"] * (((g["hip_height_mm"] - d["hip_height_m"] * 1000.0) / SCALE["depth"]) ** 2),
        "knee": W["knee"] * _band(g["knee_flexion"], *bands["knee"], SCALE["knee"]),
        "hipflex": W["hipflex"] * _band(g["hip_flexion"], *bands["hipflex"], SCALE["hipflex"]),
        "torso": W["torso"] * _band(g["torso"], *bands["torso"], SCALE["torso"]),
        "below": W["below"] * _band(g["hip_minus_knee_mm"], *bands["below"], SCALE["below"]),
        "hipback": W["hipback"] * _band(g["hip_back_mm"], *bands["hipback"], SCALE["hipback"]),
        "parallel": W["parallel"] * _band(g["shin_torso_parallel"], *bands["parallel"], SCALE["parallel"]),
        "arms": W["arms"] * (_band(float(g["spec"]["arm_flex"]), *bands["arm_flex"], SCALE["arm_flex"])
                            + _band(float(g["spec"]["elbow"]), *bands["elbow"], SCALE["elbow"])),
        "df_soft": W["df_soft"] * _band(df_eff, *bands["df"], SCALE["df"]),
        "shin_soft": W["df_soft"] * _band(g["shin"], *bands.get("shin", [20.0, 55.0]), SCALE["shin"]),
        "df": W["df"] * _gt(df_eff, df_avail, SCALE["df_hard"]),
        "knee_hard": W["knee_hard"] * _gt(g["knee_flexion"],
                                         float(prob["rom_hard"].get("knee_flexion", 140.0)), SCALE["knee_hard"]),
        "hipback_hard": W["hipback_hard"] * _gt(g["hip_back_mm"], 185.0, SCALE["hipback_hard"]),
    }
    return sum(terms.values()), terms


def heel_df_bonus(prob):
    """뒤꿈치가 들린 만큼 발목 배굴곡 가용량이 늘어난다(발 pitch 만큼 상쇄).

    heel 46mm, 발볼~뒤꿈치 0.20 m → pitch ≈ atan(46/200) = 12.9°.
    """
    h = prob.get("heel_lift_mm", 0.0)
    return math.degrees(math.atan2(max(0.0, h), 200.0))


def solve(prob, sk=None, body_mass_kg=None, x0=None, verbose=False):
    """pattern search(결정적). 반환: q*, 진단, 스펙."""
    geo = LegGeometry(sk, body_mass_kg or float(prob["subject"].get("mass_kg", 75.0)))
    bands = _bands_from_rules(prob)
    ankle = ankle_for_heel(prob)

    # ---- 초기해: 깊이 목표 + DF 여유 + torso prior 중심
    d = prob["depth"]
    a0 = float(d["hip_angle_deg"])
    b0 = min(prob["df_available_deg"] + heel_df_bonus(prob), 0.5 * (bands["knee"][1] + bands["knee"][0]) - a0 + 2)
    b0 = max(b0, 26.0)
    T0 = 0.5 * (bands["torso"][0] + bands["torso"][1])
    # 다중 시작(결정적·고정 순서) — 단일 좌표하강은 허용폭 끝에 붙은 국소해에 갇힌다.
    starts = [x0 or [a0, b0, T0, 45.0, 15.0],
              [a0, b0 - 2.0, T0 + 4.0, 42.0, 14.0],
              [a0 + 2.0, b0 + 2.0, T0 - 3.0, 50.0, 16.0],
              [a0 - 2.0, b0 + 3.0, T0 + 2.0, 38.0, 18.0]]

    def f(xx):
        gg = geo.evaluate(prob, xx[0], xx[1], xx[2], xx[3], xx[4], ankle)
        c, _ = cost(prob, gg, bands)
        return c, gg

    best = float("inf")
    gbest = None
    x = starts[0]
    iters = 0
    for x_start in starts:
        x = list(x_start)
        cur, gcur = f(x)
        iters += 1
        steps = [2.0, 2.0, 2.0, 3.0, 3.0]
        for _ in range(7):
            improved = True
            while improved:
                improved = False
                for i in range(len(x)):
                    for sgn in (+1, -1):
                        y = list(x)
                        y[i] += sgn * steps[i]
                        if y[1] < 10.0 or y[1] > 55.0 or y[2] < 5.0 or y[2] > 60.0:
                            continue
                        if y[3] < -10.0 or y[3] > 100.0 or y[4] < 0.0 or y[4] > 60.0:
                            continue
                        if y[0] < 40.0 or y[0] > 135.0:
                            continue
                        cc, gg = f(y)
                        iters += 1
                        if cc < cur - 1e-9:
                            cur, gcur, x = cc, gg, y
                            improved = True
            steps = [s * 0.5 for s in steps]
        if cur < best:
            best, gbest = cur, gcur

    _, terms = cost(prob, gbest, bands)
    active = [k for k, v in sorted(terms.items(), key=lambda kv: -kv[1]) if v > 1e-4]
    diag = dict(cost=round(best, 6), iterations=iters, terms={k: round(v, 6) for k, v in terms.items()},
                active_constraints=active[:5], bands={k: [round(v, 1) for v in val] for k, val in bands.items()},
                df_available_deg=round(prob["df_available_deg"] + heel_df_bonus(prob), 2))
    if verbose:
        print("[balance] %s cost %.5f  active %s" % (prob["id"], best, active[:4]))
        for k, v in sorted(terms.items(), key=lambda kv: -kv[1]):
            if v > 1e-5:
                print("   %-12s %.5f" % (k, v))
    return gbest, diag, gbest["spec"]


def ankle_for_heel(prob):
    """뒤꿈치 띄움 → 발 pitch(도). 발목~발볼 0.20 m 지렛대 기준(렌더에서 실측 검증)."""
    h = prob.get("heel_lift_mm", 0.0)
    if h <= 5.0:
        return 0.0
    return round(math.degrees(math.atan2(h, 200.0)) * 1.9, 1)   # rig 실측 보정계수 1.9(아래 주석)


#    ※ 보정계수 1.9 의 근거: 렌더 rig 은 발가락(ToeBase) 본이 회전하지 않아 발 pitch 28° 가
#      실제 뒤꿈치 띄움 45.9 mm 를 낸다(01 v6 실측). 기하식만 쓰면 24 mm 로 과소평가된다.
#      solve_01.py 가 렌더 매니페스트의 heel_mm 으로 이 값을 다시 맞춘다(자기보정).


# ---------------------------------------------------------------- 누운 자세(벤치)
def fk_supine(sk, spec):
    """누운 자세 FK — pose_v4(각도) → spine(척추 분배) → **root 회전(마지막)**.

    반환 pos 는 월드(m). 앵커는 Hips 이므로(강체 회전) 호출 쪽이 접지면까지 평행이동한다.

    `toe_flat=True` 면 발가락(ToeBase)을 발(Foot)에 고정하지 않고 spec 의 `toe` 값을 그대로 쓴다.
    엎드려 발끝으로 딛는 자세(푸시업)에서는 발등이 아니라 **발가락이 바닥에 평평하게** 놓여야 하므로
    `toe = −root_pitch` 를 주고 이 플래그로 toe_follow 를 끈다(플랭크·벤치 등은 종전 그대로).
    """
    rig = SK._RigStub(sk.head)
    D = P4.solve(rig, spec)
    D = SP.apply(D, spec["torso"], profile=spec.get("profile", "neutral"))
    D = P4.apply_root(D, spec.get("root_pitch", -90.0),
                      toe_follow=not bool(spec.get("toe_flat", False)))
    pos = rig.apply(D)
    return pos, D, rig


def _pad_patch(center, r_m=0.05, n=8, z=None):
    """패드 접점 주위의 작은 원판 — 지지면 계산용(점 하나면 볼록껍질이 무너진다)."""
    c = np.asarray(center, float)
    zz = float(c[2] if z is None else z)
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r_m * np.cos(ang), c[1] + r_m * np.sin(ang), np.full(n, zz)], axis=1)


class SupineGeometry:
    """누운 자세(벤치프레스·힙스러스트) — 다리 폐쇄식 + 5점 접지 + CoM/지지면.

    `LegGeometry` 가 '발로 서서 바닥을 딛는' 자세를 다룬다면, 이쪽은 **등·둔근이 패드에**
    닿고 **두 발이 바닥에** 닿는 자세를 다룬다. 접지 조건이 두 면(pad z=450, floor z=0)이라
    기존 `ground()`(발바닥만 z=0)로는 맞출 수 없다.

        import balance as BAL
        geo = BAL.SupineGeometry(sk, pad_z=0.45)
        out = geo.evaluate(spec, station=station, ankles={"Left": (0.15,-0.36,0.123), …})

    반환 dict 는 `LegGeometry.evaluate` 와 **같은 키**를 갖는다(qc.evaluate 호환) + `contacts`(5점 접지).
    """

    def __init__(self, sk=None, pad_z=0.45, floor_z=0.0, body_mass_kg=75.0, root_pitch=-90.0,
                 leg_out_deg=12.0, shin_out_deg=0.0, ankle_h_m=0.123):
        self.sk = sk or SK.load()
        self.pad_z = float(pad_z)
        self.floor_z = float(floor_z)
        self.body_mass_kg = float(body_mass_kg)
        self.root_pitch = float(root_pitch)
        self.leg_out_deg = float(leg_out_deg)
        self.shin_out_deg = float(shin_out_deg)
        self.ankle_h_m = float(ankle_h_m)

    @property
    def ankle_z_m(self):
        """발바닥(메시)이 z=0 에 닿는 발목 관절 높이.

        해석 곡격의 발목 높이 0.1238 m 에서 메시 오프셋(−3.8 mm)을 보정한다.
        """
        return self.ankle_h_m - CV.SOLE_MESH_OFFSET_MM / 1000.0

    def ankle_targets(self, y_m, x_m=0.17):
        """발목 목표(월드) — 두 발바닥(메시)이 z=0 에 평평하게 닿는 높이.

        리그는 오른 발목이 왼쪽보다 4 mm 높다(발목~솔 오프셋이 다르다). 그래서 **변마다**
        목표 높이를 다르게 준다 — 같은 높이로 주면 한쪽 발만 4 mm 뜨거나 파묻힌다.
        """
        return {s: (float(x_m) * (1.0 if s == "Left" else -1.0), float(y_m),
                    float(self.sk.ankle_h[s]) - CV.SOLE_MESH_OFFSET_MM / 1000.0)
                for s in ("Left", "Right")}

    # ------------------------------------------------------------ 다리 폐쇄식
    def legs_from_ankle(self, hip_world, ankle_world, side="Left", L1=None, L2=None,
                        leg_out_deg=None, shin_out_deg=None):
        """고관절·발목 월드 좌표 → (hip, shin) 각. 시상면 2-link 폐쇄식(반복 없음).

        pose_v4 규약(넙다리 = [lo, −sin h, −cos h])을 그대로 쓰므로 월드 벡터를 **몸통 좌표로
        되돌린 뒤** 풀고, 복원하면 root 회전이 자동으로 맞는다.
        """
        head = self.sk.head
        L1 = float(L1 if L1 is not None else np.linalg.norm(head[f"{side}Leg"] - head[f"{side}UpLeg"]))
        L2 = float(L2 if L2 is not None else np.linalg.norm(head[f"{side}Foot"] - head[f"{side}Leg"]))
        lo = self.leg_out_deg if leg_out_deg is None else float(leg_out_deg)
        so = self.shin_out_deg if shin_out_deg is None else float(shin_out_deg)
        R = P4.root_rot(self.root_pitch)
        v = R.T @ (np.asarray(ankle_world, float) - np.asarray(hip_world, float))
        a1 = L1 * math.cos(math.radians(lo))
        a2 = L2 * math.cos(math.radians(so))
        Dp = math.hypot(float(v[1]), float(v[2]))
        if Dp > a1 + a2 - 1e-6 or Dp < abs(a1 - a2) + 1e-6:
            return dict(feasible=False, hip=0.0, shin=0.0, knee=0.0,
                        residual_mm=round((Dp - (a1 + a2)) * 1000, 1), dist_m=Dp, reach_m=a1 + a2)
        cos_i = (a1 * a1 + a2 * a2 - Dp * Dp) / (2 * a1 * a2)
        # pose_v4 의 `knee` 는 **굴곡이 아니라 포함각**(= 180 − 해부학적 굴곡)이다.
        # 두 점(고관절·발목)과 두 길이로 풀린 삼각형의 무릎 내각이 곷 그 값이다.
        knee = math.degrees(math.acos(max(-1.0, min(1.0, cos_i))))
        psi = math.degrees(math.atan2(-float(v[1]), -float(v[2])))     # 힙→발목 방향(몸 기준)
        cos_a = (a1 * a1 + Dp * Dp - a2 * a2) / (2 * a1 * max(Dp, 1e-9))
        alpha = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
        hip = psi + alpha          # 무릎이 힙-발목 선보다 몸 앞(−Y)으로 나간 해
        shin = 180.0 - knee - hip
        # 검산: 같은 규약으로 발목을 다시 만든다 (시상면만 — 옆 x 는 leg_out 이 정한다)
        h = math.radians(hip)
        ph = math.radians(hip + knee - 180.0)
        back = np.array([0.0, -a1 * math.sin(h) - a2 * math.sin(ph),
                         -a1 * math.cos(h) - a2 * math.cos(ph)])
        res = float(np.linalg.norm(back[1:] - v[1:])) * 1000.0
        lateral = float(v[0] - (L1 * math.sin(math.radians(lo)) + L2 * math.sin(math.radians(so)))) * 1000.0
        return dict(feasible=True, hip=hip, shin=shin, knee=knee, psi=psi, alpha=alpha,
                    residual_mm=round(res, 2), lateral_mm=round(lateral, 1),
                    dist_m=round(Dp, 4), reach_m=round(a1 + a2, 4))

    def shin_for_hip(self, hip_world, ankle_world, hip_deg, side="Left", L1=None,
                     leg_out_deg=None):
        """공통 고관절 각이 정해졌을 때 그 변의 정강이 각 — 무릎 위치에서 발목으로 직접 잰다.

        리그는 오른 다리가 12.6 mm 짧아 좌우 해가 다르다. `pose_v4` 는 hip 은 하나(공통)·
        shin_L/shin_R 은 따로 받으므로, 변마다 발목을 **정확히** 맞출 수 있는 자유도가 있다.
        """
        head = self.sk.head
        L1 = float(L1 if L1 is not None else np.linalg.norm(head[f"{side}Leg"] - head[f"{side}UpLeg"]))
        lo = self.leg_out_deg if leg_out_deg is None else float(leg_out_deg)
        R = P4.root_rot(self.root_pitch)
        sg = 1.0 if side == "Left" else -1.0
        d_body = np.array([math.sin(math.radians(lo)) * sg,
                           -math.sin(math.radians(float(hip_deg))),
                           -math.cos(math.radians(float(hip_deg)))], float)
        knee = np.asarray(hip_world, float) + L1 * (R @ d_body)
        v = R.T @ (np.asarray(ankle_world, float) - knee)
        shin = math.degrees(math.atan2(float(v[1]), -float(v[2])))
        knee_param = 180.0 - shin - float(hip_deg)
        return dict(shin=shin, knee=knee_param, knee_world=[round(float(x), 4) for x in knee])

    # ------------------------------------------------------------ 배치
    def place(self, spec, ankles, hip_y_m=0.0, head_iter=3, legs_iter=2):
        """(몸통·아치) → 패드에 앉히고 → 머리를 닿게 하고 → 다리를 바닥 목표에 닫는다.

        ankles: {"Left": (x,y,z), "Right": (x,y,z)} 발목 관절 목표(월드 m).
                 기본 높이는 `ankle_h_m`(발바닥이 z=0 일 때 발목 높이 = rig 실측 0.123).
        """
        sp = dict(spec)
        sp.setdefault("root_pitch", self.root_pitch)
        sp.setdefault("ankle", -self.root_pitch)      # 발을 강체로 세워 바닥에 평평하게
        sp.setdefault("leg_out", self.leg_out_deg)
        sp.setdefault("shin_out", self.shin_out_deg)
        an = dict(ankles)
        # ① 1차 FK → 평행이동(골반 기준 y, 접지면 높이)
        pos, D, rig = fk_supine(self.sk, sp)
        c = CV.bench_contact_points(pos, D, pad_z=self.pad_z, floor_z=self.floor_z)
        hip_mid = 0.5 * (pos["LeftUpLeg"] + pos["RightUpLeg"])
        dy = float(hip_y_m) - float(hip_mid[1])
        dz = self.pad_z - min(c["points"][k][2] for k in ("glute", "upper_back"))
        shift = np.array([0.0, dy, dz])
        # ② 머리를 패드에 닿게(머리 각만 조정 — 목 각도는 자유도). 접점은 **이동 후** 좌표로 본다.
        for _ in range(head_iter):
            pos, D, _ = fk_supine(self.sk, sp)
            c = CV.bench_contact_points({k: np.asarray(v_, float) + shift for k, v_ in pos.items()},
                                        D, pad_z=self.pad_z, floor_z=self.floor_z)
            gap = c["gaps_mm"]["head"]
            if abs(gap) <= 0.6:
                break
            h0 = float(sp.get("head", 0.0))
            sp["head"] = h0 - gap / 2.6     # 1° ≈ 2.6 mm (머리 접점 지렛대, 앙와위 실측)
        # ③ 다리를 발목 목표에 닫는다 (패드에 앉은 뒤의 고관절 위치로)
        legs = {}
        for _ in range(legs_iter + 1):
            pos, D, _ = fk_supine(self.sk, sp)
            P = {k: np.asarray(v_, float) + shift for k, v_ in pos.items()}
            sols = {s: self.legs_from_ankle(P[f"{s}UpLeg"], np.asarray(an[s], float), side=s,
                                            leg_out_deg=float(sp.get("leg_out", self.leg_out_deg)),
                                            shin_out_deg=float(sp.get("shin_out", self.shin_out_deg)))
                    for s in ("Left", "Right")}
            legs = sols
            if not all(x["feasible"] for x in sols.values()):
                break
            err = float(np.linalg.norm(np.asarray(P["LeftFoot"], float) - np.asarray(an["Left"], float))) * 1000.0
            hip = 0.5 * (sols["Left"]["hip"] + sols["Right"]["hip"])
            sp["hip"] = hip
            # 변마다 hip·shin 을 따로 둔다(오른 다리가 12.6 mm 짧다 → 두 발목을 동시에 맞출 자유도)
            for s in ("Left", "Right"):
                sp["hip_" + ("L" if s == "Left" else "R")] = sols[s]["hip"]
                sp["shin_" + ("L" if s == "Left" else "R")] = sols[s]["shin"]
            sp["shin"] = 0.5 * (sols["Left"]["shin"] + sols["Right"]["shin"])
            legs["per_side"] = {s: dict(hip=sols[s]["hip"], shin=sols[s]["shin"],
                                        knee=sols[s]["knee"], residual_mm=sols[s]["residual_mm"])
                                for s in ("Left", "Right")}
            if err < 0.5:
                break
        pos, D, rig = fk_supine(self.sk, sp)
        P = {k: np.asarray(v_, float) + shift for k, v_ in pos.items()}
        rig.pos = P
        return dict(spec=sp, pos=P, D=D, rig=rig, shift=shift.tolist(), legs=legs)

    # ------------------------------------------------------------ 평가
    def evaluate(self, spec, ankles, bar=None, station=None, hip_y_m=0.0,
                 load=None, pad_patch_m=None):
        """한 자세를 끝까지 평가 — `LegGeometry.evaluate` 호환 키 + 5점 접지.

        bar 를 주면 합성 CoM(몸+바)으로 지지면을 판정한다(벤치프레스는 바 60 kg 이 손에 있다).
        """
        out = self.place(spec, ankles, hip_y_m=hip_y_m)
        sp, pos, D = out["spec"], out["pos"], out["D"]
        pad_top = float(station.pad_z_m if station is not None else self.pad_z)
        soles = {s: self.sk._sole_world(pos, D, s) for s in ("Left", "Right")}
        contacts = CV.bench_contact_points(pos, D, pad_z=pad_top, floor_z=self.floor_z, soles=soles)
        # 5점 지지 패치
        r = dict(head=0.045, upper_back=0.070, glute=0.060)
        r.update(pad_patch_m or {})
        groups = {}
        for k in ("head", "upper_back", "glute"):
            groups[k] = _pad_patch(contacts["points"][k], r_m=r[k], z=pad_top)
        groups["left_foot"] = soles["Left"][soles["Left"][:, 2] < soles["Left"][:, 2].min() + 0.006]
        groups["right_foot"] = soles["Right"][soles["Right"][:, 2] < soles["Right"][:, 2].min() + 0.006]
        ld = load if load is not None else (bar.load_at() if bar is not None else None)
        c, segs, m_tot = self.sk.com(pos, load=ld, body_mass_kg=self.body_mass_kg)
        c_body, _s, _m = self.sk.com(pos, body_mass_kg=self.body_mass_kg)
        sup = CV.support_polygon(groups)
        patches = sup["patches"]
        hull = [np.array(p) for p in sup["hull"]]
        margin = float(CV.poly_signed_distance(float(c[0]), float(c[1]), hull) * 1000.0)
        meas = P4.measure(out["rig"], D, sp)
        spm = SP.measure(pos, sp["torso"])
        hip = pos["LeftUpLeg"]
        knee = pos["LeftLeg"]
        ank = pos["LeftFoot"]
        align = None
        if bar is not None:
            align = CV.bar_alignment(pos, c, bar)
        return dict(spec=sp, pos=pos, D=D, rig=out["rig"], com=c, com_body=c_body, segs=segs,
                    mass=m_tot, load=ld, support=sup, patches=patches, lift_mm=0.0,
                    com_ap_mm=-float(c[1]) * 1000.0, com_body_ap_mm=-float(c_body[1]) * 1000.0,
                    margin_mm=margin,
                    hip_back_mm=(float(hip[1]) - float(ank[1])) * 1000.0,
                    hip_height_mm=(float(hip[2]) - float(self.floor_z)) * 1000.0,
                    hip_above_pad_mm=(float(hip[2]) - pad_top) * 1000.0,
                    hip_minus_knee_mm=(float(hip[2]) - float(knee[2])) * 1000.0,
                    knee_flexion=float(meas["Left"]["knee_flexion"]),
                    hip_flexion=float(meas["Left"]["hip_flexion"]),
                    torso=float(meas["torso_incline"]),
                    shin=float(meas["Left"]["shin_incline"]),
                    hip=float(sp["hip"]), spec_torso=float(sp["torso"]), spec_shin=float(sp["shin"]),
                    shin_torso_parallel=abs(float(meas["torso_incline"]) - float(meas["Left"]["shin_incline"])),
                    support_ap=sup["ap_mm"], support_center=sup["ap_center_mm"],
                    ref_ap=float(sup["ap_center_mm"]),
                    ankle_deg=float(sp.get("ankle", 0.0)),
                    contacts=contacts, bar_align=align, spine=spm, meas=meas, legs=out["legs"],
                    shift=out["shift"])


# ---------------------------------------------------------------- 엎드린 자세(플랭크)
class ProneGeometry:
    """엎드린 자세(플랭크·푸시업) — **아래팔이 바닥에, 발끝이 바닥에**.

    `SupineGeometry` 가 두 접지면(패드·바닥)을 다룬다면, 이쪽은 한 접지면(바닥 z=0)에
    아래팔과 발끝이 동시에 닿는 자세다. 몸통은 일직선(몸통선)으로 두고 **몸 전체 기울기
    (root pitch)** 를 풀어 발끝을 바닥에 맞춘다 — 어깨가 아래팔 높이(≈30 cm)에 있어
    몸이 수평이 아니라 발끝 쪽으로 내려가는 기울기가 된다(실제 플랭크와 같다).

        geo = BAL.ProneGeometry(sk, forearm_r_m=0.045, toe_h_m=0.022)
        out = geo.evaluate(spec)     # spec["hip"] 등은 pose_v4 규약

    반환: pos / D / contacts(아래팔·발끝) / body_line_deg / hip_height_mm …
    """

    def __init__(self, sk=None, floor_z=0.0, body_mass_kg=75.0, fore_h_m=0.045,
                 toe_h_m=0.022, head_top_m=0.10, fore_r_prox_m=0.052, fore_r_dist_m=0.026):
        self.sk = sk or SK.load()
        self.floor_z = float(floor_z)
        self.body_mass_kg = float(body_mass_kg)
        self.fore_h_m = float(fore_h_m)     # (참고) 아래팔 중심 높이 — 표시용
        self.toe_h_m = float(toe_h_m)       # 발끝(ToeBase) 관절 높이
        # 아래팔은 **원뿔**이다 — 팔꿈치 쪽이 두껍고 손목 쪽이 얇다(메시 실측 55 → 27 mm).
        # 중심선을 45 mm 에 맞추면 팔꿈치 살이 바닥에 4 cm 파묻힌다(v1 실측 −36.6 mm).
        # 그래서 접지는 **표면**으로 잰다: z_surface(t) = z_axis(t) − r(t).
        self.fore_r_prox_m = float(fore_r_prox_m)
        self.fore_r_dist_m = float(fore_r_dist_m)

    # ---------------------------------------------------------- 접지(아래팔 표면)
    def forearm_surface(self, pos, side="Left", n=24, floor_z=None):
        """아래팔 **표면**의 최저점 — 원뿔(근위 r_prox → 원위 r_dist)로 근사.

        반환: dict(min_m, t_min, gap_mm, r_mm, pts)
        """
        fz = self.floor_z if floor_z is None else float(floor_z)
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        a = P[f"{side}ForeArm"]          # 팔꿈치 관절
        b = P[f"{side}Hand"]             # 손목 관절
        best = (1e9, 0.0, 0.0)
        for i in range(int(n) + 1):
            t = i / float(n)
            p = a + (b - a) * t
            r = self.fore_r_prox_m * (1.0 - t) + self.fore_r_dist_m * t
            s = float(p[2] - fz) - r
            if s < best[0]:
                best = (s, t, r)
        return dict(min_m=best[0], t_min=best[1], r_mm=round(best[2] * 1000, 1),
                    gap_mm=round(best[0] * 1000, 1), axis_len_mm=round(float(np.linalg.norm(b - a)) * 1000, 1))

    def contacts(self, pos, floor_z=None):
        """아래팔(표면)·발끝 접지. gaps_mm: + = 뜸, − = 파묻힘.

        below="surface"(기본) 이면 아래팔을 **원뿔 표면**으로 잰다. below="axis" 는 v1 방식
        (팔꿈치·손목 중점 = fore_h) — 옛 수치와 비교할 때만 쓴다.
        """
        fz = self.floor_z if floor_z is None else float(floor_z)
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        out, gaps, surf = {}, {}, {}
        for s in ("Left", "Right"):
            fore = 0.5 * (P[f"{s}ForeArm"] + P[f"{s}Hand"])
            out[f"{s.lower()}_forearm"] = fore
            sf = self.forearm_surface(pos, side=s, floor_z=fz)
            surf[s.lower()] = sf
            gaps[f"{s.lower()}_forearm"] = sf["gap_mm"]
            gaps[f"{s.lower()}_forearm_axis"] = round(
                (fore[2] - fz) * 1000.0 - self.fore_h_m * 1000.0, 1)
            toe = P[f"{s}ToeBase"]
            out[f"{s.lower()}_toe"] = toe
            gaps[f"{s.lower()}_toe"] = round((toe[2] - fz) * 1000.0 - self.toe_h_m * 1000.0, 1)
        four = [gaps[k] for k in ("left_forearm", "right_forearm", "left_toe", "right_toe")]
        return dict(points={k: [round(float(x), 4) for x in v] for k, v in out.items()},
                    gaps_mm=gaps, forearm=surf,
                    n_in_contact=int(sum(1 for g in four if abs(g) <= 3.0)))

    def rest_body_line_deg(self):
        """선 자세(rest)의 몸통–다리 각 — 이 리그에서 '일직선'의 기준값(≈167.5°)."""
        H = self.sk.head
        sh = 0.5 * (np.asarray(H["LeftArm"]) + np.asarray(H["RightArm"]))
        hip = 0.5 * (np.asarray(H["LeftUpLeg"]) + np.asarray(H["RightUpLeg"]))
        toe = 0.5 * (np.asarray(H["LeftToeBase"]) + np.asarray(H["RightToeBase"]))
        v1 = sh - hip
        v2 = toe - hip
        c = float(v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        return round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 1)

    def body_line_std(self, raw=None, pos=None, base=None):
        """표준 규약(일직선 = 180°)으로 환산 — 리그 기준선(rest)을 180° 로 맞춘다."""
        b = self.rest_body_line_deg() if base is None else float(base)
        r = self.body_line_deg(pos) if raw is None else float(raw)
        return round(180.0 - (b - r), 1)

    def body_line_deg(self, pos):
        """몸통–다리 각(°) — 골반에서 잰다. 이 리그의 선 자세는 167.5°(표준 180°)."""
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        sh = 0.5 * (P["LeftArm"] + P["RightArm"])
        hip = 0.5 * (P["LeftUpLeg"] + P["RightUpLeg"])
        toe = 0.5 * (P["LeftToeBase"] + P["RightToeBase"])
        v1 = sh - hip
        v2 = toe - hip
        c = float(v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        # 어깨·골반·발끝이 한 줄 = 180° (이 리그의 선 자세 = 177.9°)
        return round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 1)

    def hip_height_mm(self, pos):
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        hip = 0.5 * (P["LeftUpLeg"] + P["RightUpLeg"])
        return round((float(hip[2]) - self.floor_z) * 1000.0, 1)

    # ---------------------------------------------------------- 배치
    def place(self, spec, pitch_lo=55.0, pitch_hi=95.0, iters=18):
        """root pitch 를 풀어 아래팔·발끝을 동시에 바닥에 앉힌다."""
        sp = dict(spec)
        lo, hi = float(pitch_lo), float(pitch_hi)

        def run(pitch):
            s2 = dict(sp, root_pitch=float(pitch))
            pos, D, rig = fk_supine(self.sk, s2)
            # 아래팔 **표면**을 바닥에: 좌·우 평균이 0 이 되도록(리그 좌·우 길이차를 반씩 나눔)
            sf = [self.forearm_surface(pos, side=s) for s in ("Left", "Right")]
            dz = -float(np.mean([s["min_m"] for s in sf]))
            pos = {k: np.asarray(v, float) + np.array([0.0, 0.0, dz]) for k, v in pos.items()}
            return pos, D, rig, dz, self.contacts(pos)

        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            pos, D, rig, dz, c = run(mid)
            toes = 0.5 * (c["gaps_mm"]["left_toe"] + c["gaps_mm"]["right_toe"])
            if abs(toes) < 0.15:
                break
            if toes < 0:          # 발끝이 바닥 아래면 몸을 더 세운다(root pitch 증가)
                lo = mid
            else:
                hi = mid
        sp["root_pitch"] = float(mid)
        sp["_shift"] = [0.0, 0.0, float(dz)]
        rig.pos = pos
        return dict(spec=sp, pos=pos, D=D, rig=rig, shift=[0.0, 0.0, float(dz)],
                    contacts=c, body_line_deg=self.body_line_deg(pos),
                    hip_height_mm=self.hip_height_mm(pos))

    # ---------------------------------------------------------- 평가
    def evaluate(self, spec, extra_checks=None):
        out = self.place(spec)
        sp, pos, D = out["spec"], out["pos"], out["D"]
        c = out["contacts"]
        groups = {}
        for s in ("Left", "Right"):
            # 아래팔 지지 패치 = **표면 최저점**이 닿는 자리(원뿔 접점, t_min)
            sf = c["forearm"][s.lower()]
            a = np.asarray(pos[f"{s}ForeArm"], float)
            b = np.asarray(pos[f"{s}Hand"], float)
            p = a + (b - a) * float(sf["t_min"])
            groups[f"{s.lower()}_forearm"] = _pad_patch(p, r_m=max(0.03, sf["r_mm"] / 1000.0),
                                                        z=self.floor_z, n=8)
            q = np.asarray(c["points"][f"{s.lower()}_toe"], float)
            groups[f"{s.lower()}_toe"] = _pad_patch(q, r_m=0.030, z=self.floor_z, n=6)
        com, segs, m_tot = self.sk.com(pos, body_mass_kg=self.body_mass_kg)
        sup = CV.support_polygon(groups)
        hull = [np.array(p) for p in sup["hull"]]
        margin = float(CV.poly_signed_distance(float(com[0]), float(com[1]), hull) * 1000.0)
        meas = P4.measure(out["rig"], D, sp)
        spm = SP.measure(pos, sp["torso"])
        return dict(spec=sp, pos=pos, D=D, rig=out["rig"], com=com, segs=segs, mass=m_tot,
                    support=sup, patches=sup["patches"], com_ap_mm=-float(com[1]) * 1000.0,
                    margin_mm=margin, contacts=c, body_line_deg=out["body_line_deg"],
                    hip_height_mm=out["hip_height_mm"], spine=spm, meas=meas,
                    knee_flexion=float(meas["Left"]["knee_flexion"]),
                    hip_flexion=float(meas["Left"]["hip_flexion"]),
                    elbow_flexion=float(meas["Left"]["elbow_flexion"]),
                    shoulder_flexion=float(meas["Left"]["shoulder_flexion"]),
                    torso=float(meas["torso_incline"]), shift=out["shift"])


class PushupGeometry(ProneGeometry):
    """푸시업 — **손바닥이 바닥에**, 발가락이 바닥에. 플랭크(ProneGeometry)는 아래팔 접지지만
    푸시업은 손 접지다. 접지점만 바꾸고 나머지(몸통선·발끝·지지면)는 그대로 쓴다.

        geo = BAL.PushupGeometry(sk)
        out = geo.evaluate(spec)      # spec: pose_v4 각도 + elbow/arm_flex + hip

    v4 (2026-12-03) — 사용자 3차 지적("엄지손가락이 위로 쳐들려있는거나 발이 이상하게 굽혀있는"):
      ㉮ **엄지**: 손 프리셋 `floor_flat_push`(finger_rig5) — 엄지 지절을 펴 CMC 43 → 끝 13 mm 로
         내려앉혀 엄지 살이 매트에 닿는다. `fingers="floor_flat_push"` 로 쓴다.
      ㉯ **발**: 발등을 더 세우고(`ankle` 20→8, 발 기울기 39→50°) 발가락을 살짝 내려
         `toe_ext` 30° 로 **발끝 살**로 딛는다 — 종전에는 발가락이 발 밑으로 완전히 접혀
         (발가락 sole 이 바닥) '주먹'처럼 보였다. 접지점이 달라지므로 `toe_h_m` 동반(30° 73.7 mm).

    v2 (2026-12-03) — 손·발목·발끝을 "누가 봐도" 고친 세 가지
      ㉠ **손목을 펴서 손바닥을 평평하게**: 종전에는 손(Hand) 축이 전완과 같은 평면 각
         (flex+elbow+wrist)으로만 정해져, 손이 52° 아래로 꽂혔다. 손바닥 법선을 아래로
         맞추려는 트위스트가 손 축과 수직이 아니어서 손가락이 바닥을 143 mm 뚫었다.
         → `wrist = 90 + root_pitch − flex − elbow` 로 두어 **손 축을 월드 수평**에 놓는다
         (손목 폄 ≈ 52°). 그러면 손바닥·손가락이 플랭크와 같은 자리(floor_flat)에 눕는다.
      ㉡ **손바닥 접지 기준 = 손목 − 46 mm**: 메시 실측(06: 손목 45 mm 에서 손바닥 −0.9 mm).
         종전 30 mm 는 살을 16 mm 파묻었다.
      ㉢ **발가락을 펴서 발볼로 딛는다**: 종전에는 발가락이 발(Foot)에 강체로 묶여(toe_follow)
         발등이 꺾인 채 발끝이 바닥을 53 mm 뚫었다. 푸시업은 발목 배굴곡으로 **발볼·발가락이
         바닥에 평평**하고 뒤꿈치가 서야 한다 → `toe = −root_pitch`(발가락을 월드 수평으로) +
         `toe_flat`(toe_follow 해제), 접지 기준은 ToeBase 관절 37.6 mm(메시 실측: 발가락이
         평평할 때 관절에서 발바닥까지).
    """

    # 메시 실측 상수(2026-12-03, formcheck_rig): 손이 평평할 때 손목 관절 → 손바닥 살 46 mm,
    # 발가락이 평평할 때 ToeBase 관절 → 발가락 살 46.9 mm(발끝을 몸 바깥으로 돌려 눕힌 뒤 메시 실측:
    # 관절 37.6 mm 에서 발끝 살이 바닥을 −9.3 mm 뚫었다). 렌더가 매번 같은 값으로 잰다.
    PALM_R_M = 0.046
    TOE_FLAT_H_M = 0.0469

    def __init__(self, sk=None, palm_r_m=None, toe_flat_h_m=None, **kw):
        super().__init__(sk, **kw)
        self.palm_r_m = float(self.PALM_R_M if palm_r_m is None else palm_r_m)
        self.toe_flat_h_m = float(self.TOE_FLAT_H_M if toe_flat_h_m is None else toe_flat_h_m)
        self.toe_ext_deg = 0.0      # 발가락 총 회전(도) — 0 = 발 sole 이 바닥(발가락이 발 밑으로 접힌 평평한 자세)

    def hand_surface(self, pos, side="Left"):
        """손바닥 표면 최저점 — 손목 관절 z 에서 손바닥 살 두께(palm_r) 만큼 아래."""
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        z = float(P[f"{side}Hand"][2]) - self.palm_r_m
        return dict(min_m=z - self.floor_z, gap_mm=round((z - self.floor_z) * 1000.0, 1),
                    r_mm=round(self.palm_r_m * 1000.0, 1))

    def contacts(self, pos, floor_z=None):
        fz = self.floor_z if floor_z is None else float(floor_z)
        P = {k: np.asarray(v, float) for k, v in pos.items()}
        out, gaps = {}, {}
        for s in ("Left", "Right"):
            k = s.lower()
            out[f"{k}_hand"] = P[f"{s}Hand"]
            gaps[f"{k}_hand"] = round((float(P[f"{s}Hand"][2]) - self.palm_r_m - fz) * 1000.0, 2)
            out[f"{k}_toe"] = P[f"{s}ToeBase"]
            gaps[f"{k}_toe"] = round((float(P[f"{s}ToeBase"][2]) - fz) * 1000.0
                                     - self.toe_flat_h_m * 1000.0, 1)
        four = [gaps[k] for k in gaps]
        return dict(points={k: [round(float(x), 4) for x in v] for k, v in out.items()},
                    gaps_mm=gaps, forearm={}, n_in_contact=int(sum(1 for g in four if abs(g) <= 3.0)))

    # ---------------------------------------------------------- 손·발가락을 바닥에 눕히는 각
    @staticmethod
    def wrist_for_flat_hand(spec, pitch):
        """손 축(손목→손허리)이 **월드 수평**이 되는 손목 폄 각(도).

        pose_v4 의 사슬은 손 축을 flex+elbow+wrist 하나의 평면 각으로 정한다. 월드 각은
        α = (90 − root_pitch) + (flex+elbow+wrist) 이므로 α = 180(=앞 수평) 에서
        wrist = 90 + root_pitch − flex − elbow. 52° 안팎 — 해부학적 손목 폄 범위(≤ 70°).
        """
        return 90.0 + float(pitch) - float(spec.get("arm_flex", 0.0)) - float(spec.get("elbow", 0.0))

    @staticmethod
    def palm_for_flat_hand(pitch):
        """손바닥 법선 목표(몸통 좌표) — 월드 −Z(바닥) 를 root_pitch 로 되돌린 값."""
        a = math.radians(float(pitch))
        return [0.0, -math.sin(a), -math.cos(a)]

    # ---------------------------------------------------------- 팔 사슬(3D) — 어깨 외전 45°
    ARM_DEF = dict(abduct=42.0, ua_drop=6.0, fore_tilt=12.0, hand_out=0.050)

    def arm_world_dirs(self, spec):
        """팔 사슬의 **월드 방향** 목표 — 푸시업 하단의 해부 배치.

        카탈로그 front: "팔꿈치는 몸통에서 약 45°, 뒤쪽". 옆에서 보면 위팔은 뒤·옆으로 빠지고
        (거의 수평), 전완은 거의 수직으로 내려와 **손이 어깨 바로 아래(약간 뒤)** 에 온다.
        종전 평면 사슬은 어깨 외전을 위팔·전완에 똑같이 걸어 손이 어깨보다 80 mm 앞(얼굴 아래)으로
        나갔다 — 여기서는 위팔 외전과 전완 안쪽 기울기를 따로 줘서 손을 어깨 아래로 되돌린다.

        반환: (위팔 방향, 전완 방향, 손 축 방향, 손목 폄 도) — 모두 월드.
        """
        d = dict(self.ARM_DEF)
        d.update(spec.get("arm") or {})
        H = self.sk.head
        L1 = float(np.linalg.norm(np.asarray(H["LeftForeArm"]) - np.asarray(H["LeftArm"])))
        L2 = float(np.linalg.norm(np.asarray(H["LeftHand"]) - np.asarray(H["LeftForeArm"])))
        f = math.radians(float(d["abduct"]))
        du = math.radians(-(90.0 - float(d["ua_drop"])))       # 위팔: 뒤·옆, 수평에서 ua_drop 만큼 아래
        ua = np.array([math.sin(f), -math.sin(du) * math.cos(f), -math.cos(du) * math.cos(f)])
        # 전완 횡성분: 손(손목)의 옆 오프셋이 hand_out 이 되도록 역산(팔꿈치는 옆으로 나가 있다)
        lat_f = (float(d["hand_out"]) - L1 * math.sin(f)) / max(L2, 1e-6)
        lat_f = float(max(-0.95, min(0.95, lat_f)))
        ff = math.asin(lat_f)
        df = math.radians(float(d["fore_tilt"]))               # 전완: 수직에서 앞으로 fore_tilt
        fa = np.array([lat_f, -math.sin(df) * math.cos(ff), -math.cos(df) * math.cos(ff)])
        hand = np.array([0.0, -1.0, 0.0])                      # 손 축 = 월드 수평 앞 (손바닥이 눕는다)
        wrist = 90.0 - float(d["fore_tilt"])                   # 전완-손 사이 각
        return ua, fa, hand, wrist

    @staticmethod
    def _to_body(v, pitch):
        """월드 방향 → 몸통 좌표. apply_root 가 left-multiply(R) 이므로 역은 R^T.

        R = Rx(pitch): world_y = c·body_y − s·body_z, world_z = s·body_y + c·body_z
        ⇒ body_y = c·world_y + s·world_z, body_z = −s·world_y + c·world_z
        (검산: palm_for_flat_hand 가 월드 −Z → [0, −sin p, −cos p] 를 준다)
        """
        a = math.radians(float(pitch))
        c, s = math.cos(a), math.sin(a)
        v = np.asarray(v, float)
        return [float(v[0]), float(c * v[1] + s * v[2]), float(-s * v[1] + c * v[2])]

    def place(self, spec, pitch_lo=45.0, pitch_hi=100.0, iters=22):
        """root pitch 를 풀어 **손바닥·발가락**을 동시에 바닥에 앉힌다.

        매 시도마다 pitch 에 맞춰 ㉠ 손목(손 축 수평) · ㉡ 손바닥 법선(월드 아래) ·
        ㉢ 발가락(toe = −pitch, 월드 수평) 을 다시 준다 — 세 값이 pitch 에 종속이라
        이분법 안에서 같이 갱신하지 않으면 해가 손·발 각도와 어긋난다.
        """
        sp = dict(spec)
        lo, hi = float(pitch_lo), float(pitch_hi)
        use_arm = bool(sp.get("arm"))
        # toe_ext: 발가락 본의 **월드** X 회전(도). 0 = 발가락 sole 이 바닥에 평평(접힌 발가락),
        # 30 = 발끝을 조금 더 내려 발끝 살로 딛는다(발등이 더 서서 '발끝으로 선' 모양).
        # 값이 커지면 발끝 접지점(= ToeBase 관절 높이)도 커지므로 toe_h_m 을 함께 준다
        # (메시 실측: 0° 46.4 mm · 30° 73.7 mm). 없으면 클래스 기본값.
        self.toe_ext_deg = float(sp.get("toe_ext", 0.0))
        self.toe_flat_h_m = float(sp.get("toe_h_m", self.TOE_FLAT_H_M))

        def dressed(pitch):
            s2 = dict(sp, root_pitch=float(pitch), toe_flat=True,
                      toe=self.toe_ext_deg - float(pitch))
            if s2.get("ground", "floor_flat") == "floor_flat":
                s2["palm"] = self.palm_for_flat_hand(pitch)
            if s2.get("wrist_free", True):
                s2["wrist"] = self.wrist_for_flat_hand(s2, pitch)
            if use_arm:
                ua, fa, hand, wrist = self.arm_world_dirs(sp)
                s2["ua_dir"] = self._to_body(ua, pitch)
                s2["fa_dir"] = self._to_body(fa, pitch)
                s2["hand_dir"] = self._to_body(hand, pitch)
                s2["wrist"] = float(wrist)
            return s2

        def run(pitch):
            s2 = dressed(pitch)
            pos, D, rig = fk_supine(self.sk, s2)
            dz = -float(np.mean([self.hand_surface(pos, side=s)["min_m"] for s in ("Left", "Right")]))
            pos = {k: np.asarray(v, float) + np.array([0.0, 0.0, dz]) for k, v in pos.items()}
            return pos, D, rig, dz, self.contacts(pos), s2

        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            pos, D, rig, dz, c, s2 = run(mid)
            toes = 0.5 * (c["gaps_mm"]["left_toe"] + c["gaps_mm"]["right_toe"])
            if abs(toes) < 0.2:
                break
            if toes < 0:          # 발끝이 바닥 아래 → 몸을 더 세운다
                lo = mid
            else:
                hi = mid
        sp = dict(s2)
        sp["root_pitch"] = float(mid)
        sp["_shift"] = [0.0, 0.0, float(dz)]
        rig.pos = pos
        return dict(spec=sp, pos=pos, D=D, rig=rig, shift=[0.0, 0.0, float(dz)],
                    contacts=c, body_line_deg=self.body_line_deg(pos),
                    hip_height_mm=self.hip_height_mm(pos))

    def evaluate(self, spec, extra_checks=None):
        out = self.place(spec)
        sp, pos, D = out["spec"], out["pos"], out["D"]
        c = out["contacts"]
        groups = {}
        for s in ("Left", "Right"):
            k = s.lower()
            groups[f"{k}_hand"] = _pad_patch(np.asarray(c["points"][f"{k}_hand"], float)[:2].tolist() + [0.0],
                                             r_m=0.045, z=self.floor_z, n=8)
            q = np.asarray(c["points"][f"{k}_toe"], float)
            groups[f"{k}_toe"] = _pad_patch(q, r_m=0.030, z=self.floor_z, n=6)
        com, segs, m_tot = self.sk.com(pos, body_mass_kg=self.body_mass_kg)
        sup = CV.support_polygon(groups)
        hull = [np.array(p) for p in sup["hull"]]
        margin = float(CV.poly_signed_distance(float(com[0]), float(com[1]), hull) * 1000.0)
        meas = P4.measure(out["rig"], D, sp)
        spm = SP.measure(pos, sp["torso"])
        return dict(spec=sp, pos=pos, D=D, rig=out["rig"], com=com, segs=segs, mass=m_tot,
                    support=sup, patches=sup["patches"], com_ap_mm=-float(com[1]) * 1000.0,
                    margin_mm=margin, contacts=c, body_line_deg=out["body_line_deg"],
                    hip_height_mm=out["hip_height_mm"], spine=spm, meas=meas,
                    knee_flexion=float(meas["Left"]["knee_flexion"]),
                    hip_flexion=float(meas["Left"]["hip_flexion"]),
                    elbow_flexion=float(meas["Left"]["elbow_flexion"]),
                    shoulder_flexion=float(meas["Left"]["shoulder_flexion"]),
                    torso=float(meas["torso_incline"]), shift=out["shift"])
