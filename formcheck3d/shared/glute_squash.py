"""glute_squash — 고관절 **깊은 굴곡에서 둔근을 압착(평탄화)** 하는 공용 보정 (본 연동).

## 왜 (2026-12-02 사용자 지적)
03번 데드리프트 134° 에서 둔근이 '둥근 공'으로 남아 뒤로 매달린다. 실사 레퍼런스는
대둔근이 대퇴 쪽으로 눌려 **요추→햄스트링이 한 줄의 팽팽한 경사면**으로 이어진다.
`glute_rework` 의 조형·리웨이트(선 자세 13.04 cm)로는 여기까지밖에 안 됐고,
굽힘 보정은 ① 분리된 근육 섬 테두리가 드러나거나(강체 회전)
② LBS 2본 혼합이 134° 를 가로지르며 표면이 부풀었다(면적비 2.3+, '버섯 림').

## 방법 — 스키닝(본 연동), 셰이프키 아님
`GluteSq_L`/`GluteSq_R` 보조 본을 고관절에 두고 **본 로컬 Y 를 해부학적 후방**으로 잡는다.
굴곡각 θ 에 따라

    scale.y = 1 − SQUASH · f(θ)        # 후방(전후) 방향 압축 → '공'이 납작해진다
    location.y = −DRAW · f(θ)          # (선택) 골반 쪽으로 당김

f(θ) = clamp((θ − START) / (FULL − START), 0, 1), θ = 2·acos(ROT_W) — UpLeg 의
로컬 쿼터니언 W 에서 바로 나오므로 **포즈 솔버·종목 코드를 고칠 필요가 없다**.
선 자세(θ=0)에서 scale 1 / location 0 → 01~14 의 선 자세·다른 각도는 항등.

회전이 아니라 스케일이라 표면이 뒤집히지 않고(면적비 p90 ≈ 0.99), 웨이트는 공간장
(z 프로파일)이라 근육 섬 경계에 변형 단차가 생기지 않는다.

## 함께 쓰는 메시 정렬 — `align_islands()`
겹친 둔근 섬(27조각)은 반지름이 조각마다 2~4 mm 달라 굽히면 '층층이 쌓인 판'으로 벌어진다.
`align_islands()` 가 각 섬을 **공통 외피**에 맞춰(섬별 DC 오프셋 제거, ±CLAMP) 정렬한다.
정점 이동만 하므로 토폴로지·UV·웨이트·재질·GLUTES 발광 마스크가 그대로 유지된다.

## v3 (2026-12-02) — 순수 시상면 굴곡(sagittal pitch) 드라이버
v2 는 `UpLeg` 로컬 쿼터니언의 **W 하나**만 읽어 `θ = 2·acos(qW)` 로 굴곡각을 만들었다.
그 값은 회전축이 섞이면(외전·회전) 실제 굴곡보다 커진다 — 02번(무릎 벌림)이나 런지처럼
한쪽 다리만 굽히고 외전이 섞인 동작에서 과압착될 수 있고, 굴곡/신전의 **부호**도 없다.

v3 는 쿼터니언 4성분으로 **대퇴축이 골반 시상면에서 든 각**만 뽑는다.

    로컬 Y축(대퇴) 방향   dy = 1 − 2(qx² + qz²),  dy 는 골반 앞뒤축 성분
    dz = 2(qy·qz + qw·qx)
    pitch = −atan2(dz, dy)        # 굴곡 양수, 신전 음수

- 축이 외전으로 섞여도 pitch 는 시상면 성분만 보므로 변하지 않는다.
- 부호가 있어 **신전(음수)은 압착 0** — 뒤로 젖힌 동작에서 둔근이 눌리지 않는다.
- 드라이버 변수는 `ROT_W/X/Y/Z` 4개(LOCAL_SPACE)이고 식은 여전히 simple expression.

    import glute_squash as GS
    GS.align_islands(mesh)            # (Blender) 정점 정렬
    GS.add_bones(arm)                 # 보조 본 + 드라이버 (기본 v3 pitch)
    GS.assign_weights(mesh)           # 공간장 웨이트
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- 본/드라이버
BONE_PREFIX = "GluteSq_"
BONE_LEN_CM = 9.0          # 본 꼬리 길이(후방) — 방향만 의미
START_DEG = 60.0           # 이 굴곡각부터 작동
FULL_DEG = 134.0           # 최대 압착
SQUASH = 0.28              # 최대 28% 압축
DRAW_CM = 0.0              # 골반 쪽 당김(cm) — 0 이면 압축만

# z(cm) → 웨이트 비율(0~1). 정수리(위)는 골반 고정, 볼기주름 아래는 대퇴.
ZONE = (80.0, 112.0, 0.5, 21.0)      # z_lo, z_hi, y_min, |x|max
FEATHER = 2.5
PROFILE = [(82.0, 0.55), (86.0, 0.95), (90.0, 1.00), (96.0, 0.95),
           (102.0, 0.70), (107.0, 0.30), (111.0, 0.0)]

# 메시 정렬 파라미터
ALIGN = dict(r_max=2.4, pct=90.0, smooth_it=2, local=0.35, clamp_cm=0.45, w_min=0.25)


def squash_factor(hip_deg, start=START_DEG, full=FULL_DEG):
    """굴곡각(도) → 0~1 압착 계수."""
    if full <= start:
        raise ValueError("full must be > start")
    return float(np.clip((hip_deg - start) / (full - start), 0.0, 1.0))


def driver_expression(side="Left", squash=SQUASH, draw_cm=DRAW_CM,
                      start=START_DEG, full=FULL_DEG):
    """(v2, 호환용) qL = UpLeg 로컬 ROT_W = cos(θ/2). θ(도) = 2·acos(q)·57.29578"""
    f = (f"min(1.0, max(0.0, (2*acos(max(0.0,min(1.0,qL)))*57.29578 - {start})"
         f" / {max(full - start, 1e-6)}))")
    scale = f"1.0 - {squash}*{f}"
    loc = f"-{draw_cm / 100.0}*{f}"
    return dict(variable="qL", target_bone=f"{side}UpLeg",
                scale_y=scale, location_y=loc, factor=f)


# ---------------------------------------------------------------- v3 시상면 굴곡
DEG = 57.29577951308232
VARIANTS = ("qW", "qX", "qY", "qZ")
CHANNELS = {"qW": ("ROT_W", 0), "qX": ("ROT_X", 0), "qY": ("ROT_Y", 0), "qZ": ("ROT_Z", 0)}


def sagittal_pitch(qw, qx, qy, qz):
    """로컬 쿼터니언 → **순수 시상면 굴곡각**(도, 굴곡 양수·신전 음수).

    로컬 Y축(대퇴)의 로컬 YZ 평면 성분만 본다:
        dy = 1 − 2(qx² + qz²)   （대퇴축의 로컬 Y 성분）
        dz = 2(qy·qz + qw·qx)   （대퇴축의 로컬 Z 성분）
        pitch = −atan2(dz, dy)
    회전축이 외전·회전으로 섞여도 시상면 성분은 그대로다.
    """
    dy = 1.0 - 2.0 * (qx * qx + qz * qz)
    dz = 2.0 * (qy * qz + qw * qx)
    return -math.degrees(math.atan2(dz, dy))


def abduction(qw, qx, qy, qz):
    """같은 쿼터니언 → 외전각(도, 양수 = 외전). 검수·테스트용."""
    dy = 1.0 - 2.0 * (qx * qx + qz * qz)
    dz = 2.0 * (qy * qz + qw * qx)
    dx = 2.0 * (qx * qy - qw * qz)
    return math.degrees(math.atan2(dx, math.hypot(dy, dz)))


def pitch_expression(squash=SQUASH, draw_cm=DRAW_CM, start=START_DEG, full=FULL_DEG):
    """본 scale.y / location.y 드라이버 식 — simple expression 문자열."""
    if full <= start:
        raise ValueError("full must be > start")
    p = ("(-atan2(2.0*(qY*qZ + qW*qX), 1.0 - 2.0*(qX*qX + qZ*qZ))*57.29577951308232)")
    f = f"min(1.0, max(0.0, ({p} - {start}) / {full - start}))"
    return dict(pitch=p, factor=f,
                scale_y=f"1.0 - {squash}*{f}",
                location_y=f"-{draw_cm / 100.0}*{f}")


def weight_at_z(z, profile=None):
    """z(cm) → 0~1 압착 웨이트(선형 보간, 구간 밖은 끝값)."""
    p = np.array(profile or PROFILE, float)
    return float(np.interp(z, p[:, 0], p[:, 1]))


def weights_ok(profile=None):
    """프로파일 규칙: z 오름차순·0~1 범위·볼기주름(z 86~96)에서 0.9 이상."""
    p = np.array(profile or PROFILE, float)
    if np.any(np.diff(p[:, 0]) <= 0):
        return False
    if p[:, 1].min() < 0 or p[:, 1].max() > 1:
        return False
    return all(weight_at_z(z, profile) >= 0.9 for z in (86, 90, 94))


# ---------------------------------------------------------------- Blender
def _smooth(x, a, b):
    if b == a:
        return (x >= b).astype(np.float64)
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def align_islands(mesh_obj, **kw):
    """겹친 둔근 섬을 공통 외피로 정렬(정점 이동만). 반환: 통계 dict."""
    import glute_rework as GRW
    from mathutils import Vector, kdtree

    cfg = dict(ALIGN)
    cfg.update(kw)
    me = mesh_obj.data
    arm = [o for o in mesh_obj.users_scene[0].objects if o.type == "ARMATURE"][0]
    co = GRW.coords_cm(mesh_obj)
    idx, W = GRW.weights_of(mesh_obj)
    gi = idx["GLUTES"]
    gw = np.array([W[i].get(gi, 0.0) for i in range(len(me.vertices))])
    gmask = gw > cfg["w_min"]

    edges = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    parent = np.arange(len(me.vertices))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(i) for i in range(len(me.vertices))])

    C = {s: np.array(arm.data.bones[f"{s}UpLeg"].head_local, float) for s in ("Left", "Right")}
    side_ok = np.where(co[:, 0] >= 0, "Left", "Right")
    N = len(me.vertices)
    r = np.zeros(N)
    dirv = np.zeros((N, 3))
    for s in ("Left", "Right"):
        sel = gmask & (side_ok == s)
        d = co[sel] - C[s]
        rr = np.linalg.norm(d, axis=1)
        r[sel] = rr
        dirv[sel] = d / np.maximum(rr, 1e-6)[:, None]

    ids = np.where(gmask)[0]
    kd = kdtree.KDTree(len(ids))
    for n, i in enumerate(ids):
        kd.insert(Vector(co[i]), n)
    kd.balance()
    nb = {i: [(ids[n], dist) for (_p, n, dist) in kd.find_range(Vector(co[i]), cfg["r_max"])
              if co[ids[n], 0] * co[i, 0] >= 0] for i in ids}

    env = r.copy()
    for i in ids:
        vals = [r[j] for j, _ in nb[i]]
        if vals:
            env[i] = float(np.percentile(vals, cfg["pct"]))
    for _ in range(int(cfg["smooth_it"])):
        new = env.copy()
        for i in ids:
            acc = wsum = 0.0
            for j, dist in nb[i]:
                k = np.exp(-(dist / (cfg["r_max"] * 0.6)) ** 2)
                acc += env[j] * k
                wsum += k
            if wsum:
                new[i] = acc / wsum
        env = new

    base_off = float(np.median(env[gmask] - r[gmask]))
    clip = float(cfg["clamp_cm"])
    dc = np.zeros(N)
    for rt in np.unique(roots[gmask]):
        isl = ids[roots[ids] == rt]
        if len(isl) < 8:
            continue
        dc[isl] = float(np.clip(np.mean(env[isl] - r[isl]) - base_off, -clip, clip))
    loc = np.zeros(N)
    for i in ids:
        vals = [r[j] for j, _ in nb[i]]
        if vals:
            loc[i] = np.mean(vals) - r[i]
    delta_r = np.clip(dc + float(cfg["local"]) * loc, -clip, clip)
    delta_r[~gmask] = 0.0

    d_new = co.copy()
    d_new[gmask] = co[gmask] + dirv[gmask] * delta_r[gmask][:, None]
    delta = d_new - co
    moved = np.linalg.norm(delta, axis=1) > 1e-4
    from mathutils import Vector as V
    Minv = np.array(mesh_obj.matrix_world.inverted().to_3x3())
    d_local = (Minv @ (delta / 100.0).T).T
    for v in me.vertices:
        if moved[v.index]:
            v.co = v.co + V(tuple(float(c) for c in d_local[v.index]))
    me.update()
    return dict(moved=int(moved.sum()),
                max_cm=round(float(np.linalg.norm(delta, axis=1).max()), 3),
                mean_cm=round(float(np.linalg.norm(delta[moved], axis=1).mean()), 3),
                islands=int(sum(1 for rt in np.unique(roots[gmask])
                                if len(ids[roots[ids] == rt]) >= 8
                                and abs(dc[ids[roots[ids] == rt][0]]) > 1e-4)))


def add_bones(arm, squash=SQUASH, draw_cm=DRAW_CM, start=START_DEG, full=FULL_DEG,
              length_cm=BONE_LEN_CM, mode="pitch"):
    """보조 본 2개 + scale/location 드라이버. 반환: dict(요약).

    mode="pitch"(기본, v3) — 시상면 굴곡만 (변수 4개 ROT_W/X/Y/Z)
    mode="w"            — v2 호환 (변수 1개 ROT_W)
    """
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for side in ("Left", "Right"):
        name = f"{BONE_PREFIX}{side[0]}"
        src = eb[f"{side}UpLeg"]
        b = eb.get(name) or eb.new(name)
        b.head = src.head.copy()
        b.tail = src.head + Vector((0.0, length_cm, 0.0))   # 로컬 Y = 해부학적 후방
        b.roll = 0.0
        b.parent = eb["Hips"]
        b.use_connect = False
        b.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")

    out = {}
    for side in ("Left", "Right"):
        pb = arm.pose.bones[f"{BONE_PREFIX}{side[0]}"]
        for c in list(pb.constraints):
            pb.constraints.remove(c)
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        if mode == "w":
            spec = driver_expression(side, squash, draw_cm, start, full)
            spec["vars"] = {spec["variable"]: ("ROT_W", f"{side}UpLeg")}
        else:
            spec = pitch_expression(squash, draw_cm, start, full)
            spec["vars"] = {k: (CHANNELS[k][0], f"{side}UpLeg") for k in VARIANTS}

        def _drv(path, index, expr):
            fc = pb.driver_add(path, index)
            d = fc.driver
            d.type = "SCRIPTED"
            for v in list(d.variables):
                d.variables.remove(v)
            for name, (ttype, bone) in spec["vars"].items():
                var = d.variables.new()
                var.name = name
                var.type = "TRANSFORMS"
                t = var.targets[0]
                t.id = arm
                t.bone_target = bone
                t.transform_type = ttype
                t.transform_space = "LOCAL_SPACE"
                t.rotation_mode = "QUATERNION"
            d.expression = expr
            return d

        d1 = _drv("scale", 1, spec["scale_y"])
        d2 = _drv("location", 1, spec["location_y"])
        out[side] = dict(scale_y=spec["scale_y"], location_y=spec["location_y"],
                         vars=sorted(spec["vars"]),
                         simple=[bool(d.is_simple_expression) for d in (d1, d2)])
    return out


def assign_weights(mesh_obj, **kw):
    """둔근 밴드 공간장 웨이트: Hips/UpLeg → GluteSq 로 비율 이전."""
    import glute_rework as GRW

    zone = kw.pop("zone", ZONE)
    feather = float(kw.pop("feather", FEATHER))
    profile = kw.pop("profile", None)
    me = mesh_obj.data
    groups = {g.name: g for g in mesh_obj.vertex_groups}
    for n in (f"{BONE_PREFIX}L", f"{BONE_PREFIX}R"):
        if n not in groups:
            groups[n] = mesh_obj.vertex_groups.new(name=n)
    idx = {g.name: g.index for g in mesh_obj.vertex_groups}
    co = GRW.coords_cm(mesh_obj)
    z_lo, z_hi, y_min, x_max = zone
    f = max(feather, 1e-3)
    touched = 0
    for v in me.vertices:
        i = v.index
        x, y, z = co[i]
        mz = (GRW._smooth(np.array([z]), z_lo, z_lo + f)[0]
              * (1.0 - GRW._smooth(np.array([z]), z_hi - f, z_hi)[0]))
        my = GRW._smooth(np.array([y]), y_min, y_min + f)[0]
        mx = 1.0 - GRW._smooth(np.array([abs(x)]), x_max - f, x_max)[0]
        m = mz * my * mx * weight_at_z(z, profile)
        if m <= 1e-4:
            continue
        w_h = w_l = w_r = 0.0
        for g in v.groups:
            if g.group == idx["Hips"]:
                w_h = g.weight
            elif g.group == idx["LeftUpLeg"]:
                w_l = g.weight
            elif g.group == idx["RightUpLeg"]:
                w_r = g.weight
        base = w_h + w_l + w_r
        if base < 1e-4:
            continue
        frac = (w_l / (w_l + w_r)) if (w_l + w_r) > 1e-6 else (1.0 if x >= 0 else 0.0)
        for name, cur in (("Hips", w_h), ("LeftUpLeg", w_l), ("RightUpLeg", w_r)):
            g = groups[name]
            val = cur * (1.0 - m)
            if val <= 1e-6:
                try:
                    g.remove([i])
                except RuntimeError:
                    pass
            else:
                g.add([i], float(val), "REPLACE")
        lift = m * base
        for name, val in ((f"{BONE_PREFIX}L", lift * frac), (f"{BONE_PREFIX}R", lift * (1 - frac))):
            g = groups[name]
            if val <= 1e-6:
                try:
                    g.remove([i])
                except RuntimeError:
                    pass
            else:
                g.add([i], float(val), "REPLACE")
        touched += 1
    me.update()
    return dict(touched=touched)
