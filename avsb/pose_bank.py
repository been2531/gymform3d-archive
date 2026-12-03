"""pose_bank — A vs B 대결에 쓰는 2D 포즈 뱅크 (동작 × clean/결함 변형).

좌표는 `poses.py` 의 몸 단위(키 1.80 = 1.0, 발바닥 y=0). 값은 사람 비율로 손으로 찍었다:
발목 0.045 · 무릎 0.28 · 힙 0.53 · 어깨 0.79 · 머리중심 0.90.

한 동작의 `clean`(정답)과 결함 변형(오답)은 **같은 순간**을 찍은 두 그림이어야 한다.
그래서 렌더러(`poses.draw_pair`)가 두 포즈의 합집합 바운딩 박스로 축척을 잡고 지면을 맞춘다.

값 규칙:
  · side  : ankle·knee·hip·shoulder·elbow·wrist·head (+ far_* 로 반대쪽 다리/팔 지정)
  · front : hip_y·shoulder_y·hip_w·sh_w·knee_l/r·ankle_l/r·elbow_l/r·wrist_l/r·head
  · props : ("barbell", y, x0, x1, plate_r[, x_offset]) / ("dumbbell", wrist, deg)
            ("bench", y, x0, x1) / ("pullup", y) / "floor"
"""

from __future__ import annotations

from poses import Pose

# ---------------------------------------------------------------- squat (side)
def squat_bottom(variant: str) -> Pose:
    """백 스쿼트 바닥 자세. 결함: 뒤꿈치 들림 + 무릎이 발끝을 지나 전방으로 쏠림."""
    if variant == "clean":
        j = dict(ankle=(0.020, 0.052), knee=(0.118, 0.272), hip=(-0.078, 0.252),
                 shoulder=(0.076, 0.470), elbow=(-0.088, 0.396), wrist=(0.020, 0.488),
                 head=(0.104, 0.560), foot=0.0, face="effort")
        bar = ("barbell", 0.494, -0.300, 0.344, 0.070)
    elif variant == "heels_lift":
        j = dict(ankle=(0.048, 0.092), knee=(0.166, 0.286), hip=(-0.048, 0.256),
                 shoulder=(0.104, 0.482), elbow=(-0.060, 0.404), wrist=(0.048, 0.498),
                 head=(0.134, 0.572), foot=-24.0, face="effort")
        bar = ("barbell", 0.506, -0.272, 0.372, 0.070)
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor", bar), (), "squat_bottom", _extra("squat_bottom", variant))


# ---------------------------------------------------------------- squat (front)
def squat_front(variant: str) -> Pose:
    """정면 스쿼트. 결함: 무릎이 안쪽으로 모임(발목보다 안)."""
    if variant == "clean":
        j = dict(hip_y=0.266, shoulder_y=0.478, hip_w=0.212, sh_w=0.330,
                 knee_l=(-0.150, 0.282), knee_r=(0.150, 0.282),
                 ankle_l=(-0.104, 0.052), ankle_r=(0.104, 0.052),
                 elbow_l=(-0.244, 0.404), elbow_r=(0.244, 0.404),
                 wrist_l=(-0.306, 0.492), wrist_r=(0.306, 0.492),
                 head=(0.0, 0.584), face="effort")
        bar = ("barbell", 0.500, -0.360, 0.360, 0.070)
    elif variant == "knee_cave":
        j = dict(hip_y=0.266, shoulder_y=0.478, hip_w=0.212, sh_w=0.330,
                 knee_l=(-0.062, 0.288), knee_r=(0.062, 0.288),
                 ankle_l=(-0.104, 0.052), ankle_r=(0.104, 0.052),
                 elbow_l=(-0.244, 0.404), elbow_r=(0.244, 0.404),
                 wrist_l=(-0.306, 0.492), wrist_r=(0.306, 0.492),
                 head=(0.0, 0.584), face="effort")
        bar = ("barbell", 0.500, -0.360, 0.360, 0.070)
    else:
        raise KeyError(variant)
    return Pose("front", j, ("floor", bar), (), "squat_front", _extra("squat_front", variant))


# ---------------------------------------------------------------- deadlift
def deadlift_setup(variant: str) -> Pose:
    """컨벤셔널 데드리프트 셋업. 결함: 허리가 둥글게 말리고 어깨가 바보다 앞."""
    if variant == "clean":
        j = dict(ankle=(-0.020, 0.050), knee=(0.040, 0.268), hip=(-0.150, 0.300),
                 shoulder=(0.106, 0.440), elbow=(0.120, 0.300), wrist=(0.110, 0.152),
                 head=(0.156, 0.532), foot=0.0, face="effort", bulge=0.0)
        bar = ("barbell", 0.126, -0.300, 0.348, 0.124, 0.075)
    elif variant == "rounded_back":
        j = dict(ankle=(-0.020, 0.050), knee=(0.040, 0.268), hip=(-0.150, 0.300),
                 shoulder=(0.128, 0.418), elbow=(0.140, 0.296), wrist=(0.112, 0.152),
                 head=(0.196, 0.498), foot=0.0, face="effort", bulge=0.092)
        bar = ("barbell", 0.126, -0.300, 0.348, 0.124, 0.075)
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor", bar), (), "deadlift_setup", _extra("deadlift_setup", variant))


# ---------------------------------------------------------------- bench press
def bench_press(variant: str) -> Pose:
    """플랫 벤치 프레스(가슴까지 내린 자세). 결함: 힙이 벤치에서 뜸."""
    if variant == "clean":
        j = dict(ankle=(-0.272, 0.052), knee=(-0.222, 0.170), hip=(-0.142, 0.340),
                 shoulder=(0.020, 0.360), elbow=(0.000, 0.500), wrist=(0.020, 0.600),
                 head=(0.150, 0.372), foot=0.0, face="calm")
        props = (("bench", 0.300, -0.300, 0.340), ("barbell", 0.614, -0.240, 0.300, 0.072))
    elif variant == "hips_off":
        j = dict(ankle=(-0.272, 0.052), knee=(-0.222, 0.170), hip=(-0.142, 0.415),
                 shoulder=(0.020, 0.360), elbow=(0.000, 0.500), wrist=(0.020, 0.600),
                 head=(0.150, 0.372), foot=0.0, face="calm")
        props = (("bench", 0.300, -0.300, 0.340), ("barbell", 0.614, -0.240, 0.300, 0.072))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "bench_press", _extra("bench_press", variant))


# ---------------------------------------------------------------- overhead press
def overhead_press(variant: str) -> Pose:
    """스탠딩 오버헤드 프레스 락아웃. 결함: 허리를 젖혀 바를 뒤로 넘김."""
    if variant == "clean":
        j = dict(ankle=(0.000, 0.050), knee=(0.006, 0.280), hip=(-0.006, 0.530),
                 shoulder=(0.010, 0.790), elbow=(0.030, 0.944), wrist=(0.020, 1.090),
                 head=(0.000, 0.900), foot=0.0, face="calm")
        props = ("floor", ("barbell", 1.104, -0.300, 0.344, 0.068))
    elif variant == "lean_back":
        j = dict(ankle=(0.000, 0.050), knee=(0.006, 0.280), hip=(0.052, 0.530),
                 shoulder=(-0.026, 0.786), elbow=(-0.038, 0.940), wrist=(-0.058, 1.078),
                 head=(0.034, 0.892), foot=0.0, face="effort", bulge=-0.026)
        props = ("floor", ("barbell", 1.090, -0.330, 0.310, 0.068))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "overhead_press", _extra("overhead_press", variant))


# ---------------------------------------------------------------- plank
def plank_hold(variant: str) -> Pose:
    """포어암 플랭크. 결함: 힙이 아래로 처짐."""
    if variant == "clean":
        j = dict(ankle=(-0.880, 0.062), knee=(-0.620, 0.160), hip=(-0.340, 0.244),
                 shoulder=(0.100, 0.262), elbow=(0.058, 0.062), wrist=(0.216, 0.054),
                 head=(0.216, 0.302), foot=76.0, face="calm")
    elif variant == "hips_sag":
        j = dict(ankle=(-0.880, 0.062), knee=(-0.620, 0.120), hip=(-0.340, 0.166),
                 shoulder=(0.100, 0.262), elbow=(0.058, 0.062), wrist=(0.216, 0.054),
                 head=(0.216, 0.302), foot=76.0, face="effort")
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor",), (), "plank_hold", _extra("plank_hold", variant))


# ---------------------------------------------------------------- bent-over row
def bent_row(variant: str) -> Pose:
    """벤트오버 바벨 로우. 결함: 몸통이 일어서며 반동으로 당김."""
    if variant == "clean":
        j = dict(ankle=(-0.020, 0.050), knee=(0.020, 0.270), hip=(-0.130, 0.400),
                 shoulder=(0.062, 0.520), elbow=(-0.020, 0.472), wrist=(0.032, 0.456),
                 head=(0.100, 0.612), foot=0.0, face="effort")
        props = ("floor", ("barbell", 0.452, -0.240, 0.284, 0.064))
    elif variant == "torso_swing":
        j = dict(ankle=(-0.020, 0.050), knee=(0.020, 0.270), hip=(-0.130, 0.400),
                 shoulder=(0.100, 0.628), elbow=(0.140, 0.548), wrist=(0.052, 0.452),
                 head=(0.142, 0.724), foot=0.0, face="effort")
        props = ("floor", ("barbell", 0.448, -0.240, 0.284, 0.064))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "bent_row", _extra("bent_row", variant))


# ---------------------------------------------------------------- curl
def curl_stand(variant: str) -> Pose:
    """스탠딩 덤벨 컬(90°). 결함: 팔꿈치가 앞으로 나가고 몸이 젖혀짐."""
    if variant == "clean":
        j = dict(ankle=(0.000, 0.050), knee=(0.006, 0.280), hip=(-0.006, 0.530),
                 shoulder=(0.010, 0.790), elbow=(0.020, 0.616), wrist=(0.104, 0.752),
                 head=(0.016, 0.900), foot=0.0, face="calm")
        props = ("floor", ("dumbbell", (0.104, 0.752), 0.0))
    elif variant == "elbow_drift":
        j = dict(ankle=(0.000, 0.050), knee=(0.006, 0.280), hip=(-0.006, 0.530),
                 shoulder=(-0.046, 0.790), elbow=(0.078, 0.650), wrist=(0.150, 0.792),
                 head=(-0.026, 0.898), foot=0.0, face="calm")
        props = ("floor", ("dumbbell", (0.150, 0.792), 0.0))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "curl_stand", _extra("curl_stand", variant))


# ---------------------------------------------------------------- RDL
def rdl_hinge(variant: str) -> Pose:
    """루마니안 데드리프트. 결함: 무릎이 먼저 굽어 스쿼트처럼 내려감."""
    if variant == "clean":
        j = dict(ankle=(-0.020, 0.050), knee=(0.010, 0.268), hip=(-0.160, 0.376),
                 shoulder=(0.076, 0.506), elbow=(0.100, 0.340), wrist=(0.104, 0.184),
                 head=(0.126, 0.592), foot=0.0, face="calm")
        props = ("floor", ("barbell", 0.176, -0.280, 0.320, 0.072, 0.045))
    elif variant == "knees_take_over":
        j = dict(ankle=(-0.020, 0.050), knee=(0.062, 0.238), hip=(-0.150, 0.306),
                 shoulder=(0.058, 0.436), elbow=(0.086, 0.288), wrist=(0.104, 0.184),
                 head=(0.106, 0.520), foot=0.0, face="effort", bulge=0.030)
        props = ("floor", ("barbell", 0.176, -0.280, 0.320, 0.072, 0.045))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "rdl_hinge", _extra("rdl_hinge", variant))


# ---------------------------------------------------------------- lunge
def lunge_step(variant: str) -> Pose:
    """스플릿 런지(내려간 자세). 결함: 앞 무릎이 발끝을 훨씬 지나 쏠림."""
    if variant == "clean":
        j = dict(ankle=(0.200, 0.050), knee=(0.216, 0.246), hip=(0.020, 0.420),
                 shoulder=(0.030, 0.680), elbow=(0.010, 0.548), wrist=(0.052, 0.424),
                 head=(0.050, 0.790), foot=0.0, face="calm",
                 far_knee=(-0.286, 0.142), far_ankle=(-0.442, 0.052), far_foot=-26.0,
                 far_hip=(0.014, 0.416))
    elif variant == "knee_slam":
        j = dict(ankle=(0.186, 0.050), knee=(0.348, 0.250), hip=(0.042, 0.420),
                 shoulder=(0.108, 0.674), elbow=(0.086, 0.548), wrist=(0.130, 0.428),
                 head=(0.132, 0.786), foot=0.0, face="effort",
                 far_knee=(-0.276, 0.142), far_ankle=(-0.434, 0.052), far_foot=-26.0,
                 far_hip=(0.036, 0.416))
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor",), (), "lunge_step", _extra("lunge_step", variant))


# ---------------------------------------------------------------- push-up
def pushup_rep(variant: str) -> Pose:
    """푸시업 바닥 자세. 결함: 힙이 처져 몸이 꺾임."""
    if variant == "clean":
        j = dict(ankle=(-0.820, 0.076), knee=(-0.580, 0.150), hip=(-0.300, 0.266),
                 shoulder=(0.140, 0.300), elbow=(0.160, 0.190), wrist=(0.286, 0.046),
                 head=(0.258, 0.332), foot=74.0, face="calm")
    elif variant == "hips_sag":
        j = dict(ankle=(-0.820, 0.076), knee=(-0.580, 0.120), hip=(-0.300, 0.190),
                 shoulder=(0.140, 0.300), elbow=(0.160, 0.190), wrist=(0.286, 0.046),
                 head=(0.258, 0.332), foot=74.0, face="effort")
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor",), (), "pushup_rep", _extra("pushup_rep", variant))


# ---------------------------------------------------------------- hip thrust
def hip_thrust(variant: str) -> Pose:
    """힙 쓰러스트 상단. 결함: 갈비뼈가 벌어지고 턱이 들림(허리로 밈)."""
    if variant == "clean":
        j = dict(ankle=(-0.452, 0.050), knee=(-0.404, 0.196), hip=(-0.216, 0.344),
                 shoulder=(0.116, 0.330), elbow=(0.190, 0.240), wrist=(0.020, 0.352),
                 head=(0.236, 0.318), foot=0.0, face="calm", far_hip=(-0.210, 0.340))
        props = (("bench", 0.302, -0.010, 0.400), ("barbell", 0.380, -0.360, 0.020, 0.062, 0.0))
    elif variant == "ribs_flare":
        j = dict(ankle=(-0.452, 0.050), knee=(-0.404, 0.196), hip=(-0.216, 0.300),
                 shoulder=(0.116, 0.330), elbow=(0.190, 0.240), wrist=(0.020, 0.352),
                 head=(0.268, 0.392), foot=0.0, face="effort", bulge=-0.034,
                 far_hip=(-0.210, 0.296))
        props = (("bench", 0.302, -0.010, 0.400), ("barbell", 0.380, -0.360, 0.020, 0.062, 0.0))
    else:
        raise KeyError(variant)
    return Pose("side", j, props, (), "hip_thrust", _extra("hip_thrust", variant))


# ---------------------------------------------------------------- calf raise
def calf_raise(variant: str) -> Pose:
    """스탠딩 카프 레이즈 상단. 결함: 반만 올라가고 무릎이 굽음."""
    if variant == "clean":
        j = dict(ankle=(0.020, 0.104), knee=(0.010, 0.300), hip=(-0.004, 0.552),
                 shoulder=(0.000, 0.812), elbow=(0.004, 0.676), wrist=(0.012, 0.560),
                 head=(0.010, 0.922), foot=-40.0, face="calm")
    elif variant == "half_range":
        j = dict(ankle=(0.020, 0.062), knee=(0.046, 0.288), hip=(0.006, 0.536),
                 shoulder=(0.014, 0.796), elbow=(0.018, 0.660), wrist=(0.026, 0.544),
                 head=(0.024, 0.906), foot=-12.0, face="calm")
    else:
        raise KeyError(variant)
    return Pose("side", j, ("floor",), (), "calf_raise", _extra("calf_raise", variant))


# ---------------------------------------------------------------- lateral raise (front)
def lateral_raise(variant: str) -> Pose:
    """정면 레터럴 레이즈. 결함: 승모근이 으쓱 올라감."""
    if variant == "clean":
        j = dict(hip_y=0.530, shoulder_y=0.790, hip_w=0.200, sh_w=0.320,
                 knee_l=(-0.078, 0.282), knee_r=(0.078, 0.282),
                 ankle_l=(-0.088, 0.050), ankle_r=(0.088, 0.050),
                 elbow_l=(-0.288, 0.796), elbow_r=(0.288, 0.796),
                 wrist_l=(-0.404, 0.800), wrist_r=(0.404, 0.800),
                 head=(0.000, 0.900), face="calm")
        props = ("floor", ("dumbbell", (-0.404, 0.800), 90.0), ("dumbbell", (0.404, 0.800), 90.0))
    elif variant == "shrug":
        j = dict(hip_y=0.530, shoulder_y=0.816, hip_w=0.200, sh_w=0.320,
                 knee_l=(-0.078, 0.282), knee_r=(0.078, 0.282),
                 ankle_l=(-0.088, 0.050), ankle_r=(0.088, 0.050),
                 elbow_l=(-0.286, 0.836), elbow_r=(0.286, 0.836),
                 wrist_l=(-0.398, 0.846), wrist_r=(0.398, 0.846),
                 head=(0.000, 0.900), face="calm")
        props = ("floor", ("dumbbell", (-0.398, 0.846), 90.0), ("dumbbell", (0.398, 0.846), 90.0))
    else:
        raise KeyError(variant)
    return Pose("front", j, props, (), "lateral_raise", _extra("lateral_raise", variant))


# ---------------------------------------------------------------- pull-up (front)
def pullup_top(variant: str) -> Pose:
    """풀업 상단(정면). 결함: 반만 올라와 턱이 바 아래."""
    if variant == "clean":
        j = dict(hip_y=0.720, shoulder_y=0.980, hip_w=0.200, sh_w=0.320,
                 knee_l=(-0.098, 0.452), knee_r=(0.098, 0.452),
                 ankle_l=(-0.060, 0.246), ankle_r=(0.060, 0.246),
                 elbow_l=(-0.250, 0.930), elbow_r=(0.250, 0.930),
                 wrist_l=(-0.216, 1.060), wrist_r=(0.216, 1.060),
                 head=(0.000, 1.098), face="effort")
        props = (("pullup", 1.070),)
    elif variant == "half_rep":
        j = dict(hip_y=0.700, shoulder_y=0.988, hip_w=0.200, sh_w=0.320,
                 knee_l=(-0.098, 0.430), knee_r=(0.098, 0.430),
                 ankle_l=(-0.060, 0.226), ankle_r=(0.060, 0.226),
                 elbow_l=(-0.262, 0.908), elbow_r=(0.262, 0.908),
                 wrist_l=(-0.216, 1.060), wrist_r=(0.216, 1.060),
                 head=(0.000, 0.988), face="effort")
        props = (("pullup", 1.070),)
    else:
        raise KeyError(variant)
    return Pose("front", j, props, (), "pullup_top", _extra("pullup_top", variant))


# 결함 지점 표시(주황 점선 링) — 몸 단위 (x, y, r)
RINGS = {
    ("squat_bottom", "heels_lift"): (0.004, 0.034, 0.044),
    ("squat_front", "knee_cave"): (0.000, 0.230, 0.075),
    ("deadlift_setup", "rounded_back"): (0.024, 0.352, 0.075),
    ("bench_press", "hips_off"): (-0.142, 0.470, 0.062),
    ("overhead_press", "lean_back"): (0.036, 0.600, 0.070),
    ("plank_hold", "hips_sag"): (-0.340, 0.166, 0.080),
    ("bent_row", "torso_swing"): (-0.100, 0.430, 0.075),
    ("curl_stand", "elbow_drift"): (0.078, 0.650, 0.058),
    ("rdl_hinge", "knees_take_over"): (0.062, 0.238, 0.062),
    ("lunge_step", "knee_slam"): (0.348, 0.250, 0.060),
    ("pushup_rep", "hips_sag"): (-0.300, 0.150, 0.080),
    ("hip_thrust", "ribs_flare"): (0.020, 0.392, 0.070),
    ("calf_raise", "half_range"): (0.020, 0.010, 0.055),
    ("lateral_raise", "shrug"): (-0.130, 0.856, 0.062),
    ("pullup_top", "half_rep"): (0.000, 0.928, 0.068),
}


def _extra(name: str, variant: str) -> dict:
    r = RINGS.get((name, variant))
    return {"ring": r} if r else {}


POSES = {
    "squat_bottom": squat_bottom,
    "squat_front": squat_front,
    "deadlift_setup": deadlift_setup,
    "bench_press": bench_press,
    "overhead_press": overhead_press,
    "plank_hold": plank_hold,
    "bent_row": bent_row,
    "curl_stand": curl_stand,
    "rdl_hinge": rdl_hinge,
    "lunge_step": lunge_step,
    "pushup_rep": pushup_rep,
    "hip_thrust": hip_thrust,
    "calf_raise": calf_raise,
    "lateral_raise": lateral_raise,
    "pullup_top": pullup_top,
}


def get_pose(name: str, variant: str) -> Pose:
    if name not in POSES:
        raise KeyError(f"unknown pose {name!r}")
    return POSES[name](variant)


FAULTS = ("heels_lift", "knee_cave", "rounded_back", "hips_off", "lean_back", "hips_sag",
          "torso_swing", "elbow_drift", "knees_take_over", "knee_slam", "ribs_flare",
          "half_range", "shrug", "half_rep")


def variants(name: str) -> list[str]:
    """포즈가 실제로 가진 변형 목록(clean + 결함들) — 테스트·시트·대결 데이터가 쓴다."""
    out = []
    for v in ("clean",) + FAULTS:
        try:
            POSES[name](v)
        except KeyError:
            continue
        out.append(v)
    return out


def fault_variants(name: str) -> list[str]:
    return [v for v in variants(name) if v != "clean"]


def pose_count() -> int:
    """포즈 뱅크에 실제로 그릴 수 있는 포즈 수(동작 × 변형)."""
    return sum(len(variants(n)) for n in POSES)
