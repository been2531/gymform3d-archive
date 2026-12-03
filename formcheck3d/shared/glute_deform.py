"""glute_deform — 고관절 굴곡 시 둔근 표면 과신장(부풀음) 공용 보정 (01~14 공통).

## 진단 (2026-12-01, `work/avsb/fc03/probe_glute*.py`)

`formcheck_rig.blend` 의 둔근은 조형 자체는 정상이다(선 자세 측면에서 둔근 후방돌출 14.96 cm,
요추 뒤면 13.92 cm — 1 cm 차이의 정상 실루엣). 문제는 **고관절 134° 굴곡에서 스키닝**이다.

- GLUTES 마스크 정점 4,321개: Hips 0.92(위) → UpLeg 0.28(아래) 그라디언트.
- 03B(고관절굴곡 134.1°, 몸통 63.2°)에서 그 영역 **삼각형 면적비 mean 1.585 / p90 2.535 / max 3.714**
  (같은 자세의 ERECTOR 0.92, CORE 0.87, CALF 0.94, QUADS 1.07 — 둔근만 3배 가까이 늘어난다).
- 최대 늘어남은 z 86~87 cm(둔근 아래 가장자리·볼기주름)의 **Hips 0.45~0.52 / UpLeg 0.35~0.41 혼합 구간**.
  두 본 사이 134° 회전을 50:50 으로 섞으면 그 띠가 '커튼'처럼 늘어나 매끈한 혁(balloon)이 된다.
- 즉 원인은 ① 조형 과대 아님, ② 볼륨(거리) 팽창 아님(고관절 중심 거리비 1.003),
  **③ 관절 혼합 웨이트 띠의 표면 신장**.

## 보정

`Corrective Smooth`(rest source = original coords)를 **둔근 밴드에만** 건다.
- rest 자세에서는 정확히 항등(변형 0) — 01~14 중 선 자세·팔 동작 등은 픽셀 단위로 동일하다.
- 굴곡이 깊어질수록 늘어난 띠를 원형(rest) 곡률로 되돌려 혁을 깎는다. 다른 근육·허리 라인은
  정점 그룹 밖이라 손대지 않는다.
- 편·좌표 예외 처리가 없다. 모든 종목이 `GLUTE_FIX=1`(기본 on)로 같은 리그를 쓰면 자동 적용된다.

## 사용

    import glute_deform as GD
    GD.apply(mesh, arm, factor=0.85, iterations=6, scale=1.0)   # 렌더 스크립트에서 open 직후

파라미터 규칙(테스트가 검사): factor 0<f≤1, iterations 1~12, 그룹 밖 정점 변형 0.
"""
from __future__ import annotations

import numpy as np

GLUTE_GROUP = "GLUTES"
SMOOTH_GROUP = "GLUTE_CORRECT"
MOD_NAME = "glute_corrective_smooth"

# 기본 파라미터 — 렌더 실측으로 확정(2026-12-01).
DEFAULTS = dict(factor=0.85, iterations=6, scale=1.0, smooth_type="LENGTH_WEIGHTED",
                fade_below_cm=6.0, fade_above_cm=4.0)


def _obj(obj):
    """메시 오브젝트를 요구한다(vertex_groups/modifiers 는 오브젝트 소유)."""
    if hasattr(obj, "modifiers") and hasattr(obj, "vertex_groups"):
        return obj
    if hasattr(obj, "data") and hasattr(obj.data, "modifiers") is False and hasattr(obj, "modifiers"):
        return obj
    raise RuntimeError("mesh OBJECT (bpy Object) required")


def _weights(obj):
    idx = {g.name: g.index for g in obj.vertex_groups}
    W = [{g.group: g.weight for g in v.groups} for v in obj.data.vertices]
    return idx, W


def band_weights(obj, fade_below_cm: float = 6.0, fade_above_cm: float = 4.0,
                 arm=None) -> np.ndarray:
    """둔근 밴드 가중치(0~1). GLUTES 마스크 + 위/아래 부드러운 페이드.

    - GLUTES(w>0.5) 정점 = 1.0
    - 바로 아래(둔근 하단 → 볼기주름)로 갈수록 1.0 → 0 (fade_below_cm)
    - 바로 위(허리 라인)로 갈수록 1.0 → 0 (fade_above_cm)  → 허리 라인을 건드리지 않는다.
    거리는 GLUTES 영역의 z 최소/최대로부터의 거리(cm, 메시 로컬).
    """
    obj = _obj(obj)
    me = obj.data
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    ids = [i for i, w in enumerate(W) if w.get(gid, 0.0) > 0.5]
    co = np.array([np.array(v.co) for v in me.vertices], float)
    z = co[:, 2]
    z0, z1 = float(z[ids].min()), float(z[ids].max())
    out = np.zeros(len(me.vertices), float)
    inside = np.zeros(len(me.vertices), bool)
    inside[ids] = True
    out[ids] = 1.0
    below = (~inside) & (z < z0)
    above = (~inside) & (z > z1)
    out[below] = np.clip(1.0 - (z0 - z[below]) / max(fade_below_cm, 1e-6), 0.0, 1.0) ** 2
    out[above] = np.clip(1.0 - (z[above] - z1) / max(fade_above_cm, 1e-6), 0.0, 1.0) ** 2
    # x 방향: 몸통 폭 밖(팔 등)은 제외 — 팔이 우연히 같은 z 밴드에 있어도 영향 없게
    half = float(np.abs(co[ids, 0]).max()) + 2.0
    out[np.abs(co[:, 0]) > half] = 0.0
    return out


TUCK_KEY = "glute_tuck"


def hip_flexion_deg(arm, side: str = "Left") -> float:
    """골반(Hips) 기준 고관절 굴곡각(도). 선 자세 0°."""
    Mh = np.array(arm.data.bones["Hips"].matrix_local, float)
    Mp = np.array(arm.pose.bones["Hips"].matrix, float)
    up_r = np.array(arm.data.bones[f"{side}Leg"].head_local, float) - np.array(arm.data.bones[f"{side}UpLeg"].head_local, float)
    up_r /= np.linalg.norm(up_r)
    up_p = np.array(arm.pose.bones[f"{side}Leg"].head, float) - np.array(arm.pose.bones[f"{side}UpLeg"].head, float)
    up_p /= np.linalg.norm(up_p)
    def to_pelvis(v, M):
        R = np.linalg.inv(M)[:3, :3]
        R = R / np.cbrt(abs(np.linalg.det(R))) if abs(np.linalg.det(R)) > 1e-9 else R
        q = R @ v
        return q / np.linalg.norm(q)
    a = to_pelvis(up_r, Mh); b = to_pelvis(up_p, Mp)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def add_glute_tuck(obj, arm, depth_mm: float = 18.0, value: float = 1.0,
                   fade_below_cm: float = 8.0, key_name: str = TUCK_KEY) -> dict:
    """고관절 굴곡 연동 '둔근 압축' 셰이프키.

    뒤에 붙은 근육 덩이를 고관절 중심 쪽으로 **방사형으로 depth_mm 만큼** 당긴다(공기 빼기).
    선 자세(value 0)에서는 정확히 0 — 다른 종목·rest 는 불변.
    깊은 굴곡에서 뒤로 떡진 실루엣을 깎는 마지막 조각으로 쓴다.
    """
    obj = _obj(obj)
    me = obj.data
    co = np.array([np.array(v.co) for v in me.vertices], float)
    w = band_weights(obj, fade_below_cm=fade_below_cm)
    hips = []
    for s in ("Left", "Right"):
        hips.append(0.5 * (np.array(arm.data.bones[f"{s}UpLeg"].head_local, float)))
    key = me.shape_keys.key_blocks.get(key_name) if me.shape_keys else None
    if key is None:
        if me.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        obj.shape_key_add(name=key_name, from_mix=False)
        key = me.shape_keys.key_blocks[key_name]
    delta = np.zeros_like(co)
    n = 0
    for i in range(len(co)):
        if w[i] <= 1e-4:
            continue
        hip = hips[0] if co[i, 0] >= 0 else hips[1]
        r = co[i] - hip
        ln = float(np.linalg.norm(r))
        if ln < 1e-6:
            continue
        d = -(r / ln) * (depth_mm / 10.0) * float(w[i])
        delta[i] = d
        n += 1
    flat = delta.reshape(-1)
    key.data.foreach_set("co", (co + delta).reshape(-1))
    key.value = float(value)
    return dict(key=key_name, verts=n, depth_mm=float(depth_mm), value=float(value))


ROLL_KEY = "glute_roll"


CORRECT_KEY = "glute_correct"


def add_glute_correct(obj, arm, press_mm: float = 22.0, roll_deg: float = 14.0, sigma_cm: float = 9.0,
                      value: float = 1.0, key_name: str = CORRECT_KEY) -> dict:
    """둔근 보정 셰이프키(가우시안 마스크) = 방사형 압축 + 엉덩이 말림.

    - press_mm: 둔근 무게중심 쪽에서 고관절 중심으로 당기는 량(부피를 깎아 혁을 눌러준다)
    - roll_deg: 굴곡 방향으로 둔근 덩이를 살짝 회전시켜 뒤 실루엣을 낮춘다
    가중치는 둔근 무게중심 가우시안이라 경계 단차(노치)가 없다. 선 자세(value 0)에서는 항등.
    """
    obj = _obj(obj)
    me = obj.data
    co = np.array([np.array(v.co) for v in me.vertices], float)
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    gids = [i for i, w in enumerate(W) if w.get(gid, 0.0) > 0.5]
    key = me.shape_keys.key_blocks.get(key_name) if me.shape_keys else None
    if key is None:
        if me.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        obj.shape_key_add(name=key_name, from_mix=False)
        key = me.shape_keys.key_blocks[key_name]
    delta = np.zeros_like(co)
    n = 0
    sig = float(sigma_cm)
    for side in ("Left", "Right"):
        sign = 1.0 if side == "Left" else -1.0
        sel = [i for i in gids if co[i, 0] * sign >= -1.0]
        if not sel:
            continue
        hip = np.array(arm.data.bones[f"{side}UpLeg"].head_local, float)
        c = co[sel].mean(0) - hip
        for i in sel:
            r = co[i] - hip
            w = float(np.exp(-((np.linalg.norm(r - c) / sig) ** 2)))
            if w < 1e-3:
                continue
            ln = float(np.linalg.norm(r))
            if ln < 1e-6:
                continue
            # +X 회전: 무게중심 위쪽이 앞(-Y)으로, 아래쪽이 뒤로 → 뒤 실루엣을 낮춘다
            a = np.radians(roll_deg) * float(value) * sign * w
            ca, sa = float(np.cos(a)), float(np.sin(a))
            R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], float)
            p = hip + R @ r
            p = p - (r / ln) * (press_mm / 10.0) * w * float(value)
            delta[i] = p - co[i]
            n += 1
    key.data.foreach_set("co", (co + delta).reshape(-1))
    key.value = 1.0
    return dict(key=key_name, verts=int(n), press_mm=float(press_mm), roll_deg=float(roll_deg),
                sigma_cm=float(sigma_cm))


def install_driver(obj, arm, key_name: str = CORRECT_KEY, w_start: float = 0.757,
                   w_span: float = 0.415) -> dict:
    """셰이프키 값을 '고관절 굴곡각'에 연결하는 드라이버를 건다(01~14 공통 자동).

    UpLeg 의 **로컬 회전 사원수 W** = cos(굴곡/2) 이므로, 굴곡 0°에서 1.0,
    95°에서 0.676, 140°에서 0.342. 식: clamp((w_start - max(qL,qR)) / w_span, 0, 1).
    → 포우즈 솔버가 어떤 종목이든 본을 돌리면 드라이버가 알아서 값을 올린다(코드 훅 불필요).
    """
    obj = _obj(obj)
    me = obj.data
    if me.shape_keys is None or key_name not in me.shape_keys.key_blocks:
        raise RuntimeError("shape key missing: " + key_name)
    kb = me.shape_keys.key_blocks[key_name]
    kb.driver_remove("value")
    fc = kb.driver_add("value")
    drv = fc.driver
    drv.type = "SCRIPTED"
    for v in list(drv.variables):
        drv.variables.remove(v)
    for side in ("Left", "Right"):
        var = drv.variables.new()
        var.name = "q" + side[0]
        var.type = "TRANSFORMS"
        t = var.targets[0]
        t.id = arm
        t.bone_target = f"{side}UpLeg"
        t.transform_type = "ROT_W"
        t.transform_space = "LOCAL_SPACE"
        t.rotation_mode = "QUATERNION"
    drv.expression = f"max(0, min(1, ({w_start} - max(qL, qR)) / {w_span}))"
    return dict(key=key_name, expression=drv.expression, ok=True)


def drive_glute_correct(obj, arm, start_deg: float = 95.0, full_deg: float = 140.0,
                        press_mm: float = 22.0, roll_deg: float = 14.0, sigma_cm: float = 9.0,
                        key_name: str = CORRECT_KEY) -> dict:
    ang = hip_flexion_deg(arm)
    v = float(np.clip((ang - start_deg) / max(full_deg - start_deg, 1e-6), 0.0, 1.0))
    add_glute_correct(obj, arm, press_mm=press_mm, roll_deg=roll_deg, sigma_cm=sigma_cm,
                      value=v, key_name=key_name)
    return dict(hip_flexion_deg=round(ang, 1), value=round(v, 3), press_mm=round(press_mm * v, 1),
                roll_deg=round(roll_deg * v, 1))


def add_glute_roll(obj, arm, max_deg: float = 30.0, sigma_cm: float = 9.0, value: float = 1.0,
                   key_name: str = ROLL_KEY) -> dict:
    """고관절 굴곡 연동 '둔근 말림' 셰이프키.

    둔근 덩이를 고관절 중심으로 **굴곡 방향으로 max_deg*value 만큼 회전**시킨다.
    근육이 대퇴를 따라 끌려가며 뒤 실루엣이 깎이는 효과를 모양 왜곡 없이 낸다.
    가중치는 둔근 무게중심 가우시안 → 경계 단차(노치)가 없다.
    """
    obj = _obj(obj)
    me = obj.data
    co = np.array([np.array(v.co) for v in me.vertices], float)
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    gids = [i for i, w in enumerate(W) if w.get(gid, 0.0) > 0.5]
    if not gids:
        raise RuntimeError("GLUTES group missing")
    key = me.shape_keys.key_blocks.get(key_name) if me.shape_keys else None
    if key is None:
        if me.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        obj.shape_key_add(name=key_name, from_mix=False)
        key = me.shape_keys.key_blocks[key_name]
    delta = np.zeros_like(co)
    n = 0
    for side in ("Left", "Right"):
        sign = 1.0 if side == "Left" else -1.0
        sel = [i for i in gids if co[i, 0] * sign >= -1.0]
        if not sel:
            continue
        hip = np.array(arm.data.bones[f"{side}UpLeg"].head_local, float)
        c = co[sel].mean(0)
        sig = float(sigma_cm)
        ang = -np.radians(max_deg) * float(value) * sign  # 월드 X 축, +X 회전이 뒤로 젖힘 → 음수
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], float)
        for i in sel:
            r = co[i] - hip
            w = float(np.exp(-((np.linalg.norm(r - (c - hip)) / sig) ** 2)))
            if w < 1e-3:
                continue
            # 가중치만큼 회전(지수 매핑) — 부드러운 회전장
            a = ang * w
            ca2, sa2 = float(np.cos(a)), float(np.sin(a))
            R2 = np.array([[1, 0, 0], [0, ca2, -sa2], [0, sa2, ca2]], float)
            delta[i] = hip + R2 @ r - co[i]
            n += 1
    key.data.foreach_set("co", (co + delta).reshape(-1))
    key.value = 1.0
    return dict(key=key_name, verts=int(n), max_deg=float(max_deg), sigma_cm=float(sigma_cm))


def drive_glute_roll(obj, arm, start_deg: float = 95.0, full_deg: float = 140.0,
                     max_deg: float = 30.0, sigma_cm: float = 9.0, key_name: str = ROLL_KEY) -> dict:
    ang = hip_flexion_deg(arm)
    v = float(np.clip((ang - start_deg) / max(full_deg - start_deg, 1e-6), 0.0, 1.0))
    add_glute_roll(obj, arm, max_deg=max_deg, sigma_cm=sigma_cm, value=v, key_name=key_name)
    return dict(hip_flexion_deg=round(ang, 1), value=round(v, 3), deg=round(max_deg * v, 1))


def drive_glute_tuck(obj, arm, start_deg: float = 95.0, full_deg: float = 140.0,
                     depth_mm: float = 18.0, key_name: str = TUCK_KEY) -> dict:
    """현재 고관절 굴곡각에 맞춰 셰이프키 값을 자동 설정(선 자세 0)."""
    ang = hip_flexion_deg(arm)
    v = float(np.clip((ang - start_deg) / max(full_deg - start_deg, 1e-6), 0.0, 1.0))
    add_glute_tuck(obj, arm, depth_mm=depth_mm, value=v, key_name=key_name)
    return dict(hip_flexion_deg=round(ang, 1), value=round(v, 3), depth_mm=float(depth_mm))


def _bone_pt(arm, name, rest=True, cm=True, obj=None):
    if rest:
        v = np.array(arm.data.bones[name].head_local, float)
    else:
        v = np.array(arm.pose.bones[name].head, float)
    return v * (0.01 if cm is False else 1.0)


def mesh_islands(obj) -> np.ndarray:
    """정점별 섬 루트(union-find). 168k 정점 기준 수십 초."""
    obj = _obj(obj)
    me = obj.data
    parent = np.arange(len(me.vertices))
    edges = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    return np.array([find(i) for i in range(len(me.vertices))], dtype=np.int32)


def rigid_muscle_islands(obj, roots: np.ndarray, min_glute_frac: float = 0.5,
                         blend: float = 1.0, z_range=(74.0, 116.0)) -> dict:
    """둔근 근육 섬의 웨이트를 섬 평균으로 고정(섬 내부 늘어남 제거).

    근육 섬은 해부 모델에서 별도 껍질이다. 섬 내부에 Hips/UpLeg 그라디언트가 있으면
    134° 굴곡에서 섬 자체가 늘어나 혁이 된다. 섬 평균으로 고정하면 섬은 강체로 움직인다.
    """
    obj = _obj(obj)
    me = obj.data
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    co = np.array([np.array(v.co) for v in me.vertices], float)
    is_glute = np.array([w.get(gid, 0.0) > 0.5 for w in W])
    roots = np.asarray(roots)
    uniq = np.unique(roots[is_glute])
    done = []
    for r in uniq:
        isl = np.where(roots == r)[0]
        frac = float(is_glute[isl].mean())
        z = co[isl, 2]
        if frac < min_glute_frac or z.min() < z_range[0] or z.max() > z_range[1]:
            continue
        acc = {}
        for i in isl:
            for g, val in W[i].items():
                acc[g] = acc.get(g, 0.0) + float(val)
        tot = sum(acc.values()) or 1.0
        avg = {g: v / tot for g, v in acc.items()}
        for i in isl:
            keys = set(list(W[i].keys()) + list(avg.keys()))
            new = {}
            for g in keys:
                cur = W[i].get(g, 0.0)
                new[g] = cur * (1 - blend) + avg.get(g, 0.0) * blend
            s = sum(new.values()) or 1.0
            for g, val in new.items():
                obj.vertex_groups[g].add([int(i)], float(val / s), "REPLACE")
            # 블렌드로 0 이 된 그룹은 제거
            for g in W[i]:
                if g not in new or new[g] <= 0:
                    obj.vertex_groups[g].remove([int(i)])
        done.append(dict(root=int(r), verts=int(len(isl)), glute_frac=round(frac, 2),
                         avg_up=round(float(avg.get(idx.get("LeftUpLeg", -1), 0.0) + avg.get(idx.get("RightUpLeg", -1), 0.0)), 3)))
    return dict(islands=done, n_islands=len(done), blend=float(blend))


def sharpen_fold(obj, gain: float = 2.5, min_total: float = 0.2, sides=("Left", "Right")) -> dict:
    """볼기주름의 Hips/UpLeg 혼합 비율을 **대비 강화**해서 넓게 늘어난 전이대를 좁힌다.

    지금은 둔근 외피가 Hips 0.9 → UpLeg 0.0 으로 20 cm 에 걸쳐 섞여 있다. 134° 굴곡에서
    그 넓은 혼합대가 통째로 늘어나 매끈한 혁이 된다. 혼합 비율 s 를
    s' = 0.5 + (s-0.5)*gain (0~1 클램프) 로 밀어 전이대를 좁히면, 표면은 늘어나는 대신
    실제와 같은 **볼기주름**에서 꺾인다(섬 경계를 건드리지 않으므로 구멍 없음).
    """
    obj = _obj(obj)
    me = obj.data
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    co = np.array([np.array(v.co) for v in me.vertices], float)
    n = 0
    for side in sides:
        up = idx.get(f"{side}UpLeg"); hips = idx.get("Hips")
        if up is None or hips is None:
            continue
        sign = 1.0 if side == "Left" else -1.0
        for i, w in enumerate(W):
            if w.get(gid, 0.0) <= 0.5 or co[i, 0] * sign < -1.0:
                continue
            wu, wh = w.get(up, 0.0), w.get(hips, 0.0)
            tot = wu + wh
            if tot < min_total:
                continue
            s = wu / tot
            s2 = float(np.clip(0.5 + (s - 0.5) * gain, 0.0, 1.0))
            if abs(s2 - s) < 1e-4:
                continue
            obj.vertex_groups[up].add([int(i)], s2 * tot, "REPLACE")
            obj.vertex_groups[hips].add([int(i)], (1 - s2) * tot, "REPLACE")
            n += 1
    return dict(verts=int(n), gain=float(gain))


def apply_all(obj, arm, rigid: bool = True, rigid_blend: float = 1.0, tuck: bool = True,
              tuck_depth_mm: float = 18.0, roots=None, min_glute_frac: float = 0.5,
              start_deg: float = 95.0, full_deg: float = 140.0) -> dict:
    """공용 보정 묶음: ① 둔근 섬 강체 웨이트 ② 굴곡 연동 둔근 압축 셰이프키.

    선 자세(고관절 굴곡 0°)에서는 둘 다 항등 — 셰이프키 value 0, 웨이트는 rest 를 바꾸지 않는다.
    """
    obj = _obj(obj)
    out = {}
    if rigid:
        if roots is None:
            roots = mesh_islands(obj)
        out["rigid"] = rigid_muscle_islands(obj, roots, min_glute_frac=min_glute_frac, blend=rigid_blend)
    if tuck:
        out["tuck"] = drive_glute_tuck(obj, arm, start_deg=start_deg, full_deg=full_deg,
                                       depth_mm=tuck_depth_mm)
    return out


def femur_follow_weights(obj, arm, gain: float = 0.45, t_start: float = -0.04, t_end: float = 0.10,
                         cap: float = 0.75, sides=("Left", "Right")) -> dict:
    """둔근 하단(대퇴 부착부)이 대퇴를 더 따라가도록 UpLeg 웨이트를 올린다.

    둔근은 이는곳(장골)은 골반, 닿는곳(대퇴·장경인대)은 **대퇴**를 따라야 한다.
    지금은 상단 0.92 → 하단 0.28 이라 134° 굴곡에서 근육 덩이가 골반에 붙은 혁으로 남는다.

    t = 대퇴축 진행도(0=고관절, 1=무릎). t_start~t_end 구간에서 gain 만큼 UpLeg 를 올리고
    (cap 상한), 올린 만큼 Hips/Spine02 에서 비율대로 덜어낸다(합 1 유지).
    """
    obj = _obj(obj)
    me = obj.data
    idx, W = _weights(obj)
    gid = idx[GLUTE_GROUP]
    ids = [i for i, w in enumerate(W) if w.get(gid, 0.0) > 0.5]
    co = np.array([np.array(v.co) for v in me.vertices], float)
    changed = 0
    out = {}
    for side in sides:
        up = idx[f"{side}UpLeg"]
        leg = idx[f"{side}Leg"]
        g_up = obj.vertex_groups[f"{side}UpLeg"]
        g_hip = obj.vertex_groups["Hips"]
        g_sp2 = obj.vertex_groups["Spine02"] if "Spine02" in idx else None
        hip = _bone_pt(arm, f"{side}UpLeg")
        knee = _bone_pt(arm, f"{side}Leg")
        d = knee - hip
        L = float(np.linalg.norm(d))
        d /= L
        # 좌우 판별: 정점이 해당 고관절 쪽인가
        side_sign = 1.0 if side == "Left" else -1.0
        n = 0
        for i in ids:
            if co[i, 0] * side_sign < -1.0:      # 반대편 둔근
                continue
            t = float((co[i] - hip) @ d) / L
            if t > t_end or t < t_start - 0.12:
                continue
            k = float(np.clip((t - t_start) / max(t_end - t_start, 1e-6), 0.0, 1.0))
            k = k * k * (3 - 2 * k)              # smoothstep
            w = W[i]
            wa = w.get(up, 0.0)
            target = min(cap, wa + gain * k * (cap - wa))
            add = target - wa
            if add <= 1e-4:
                continue
            rest = wa + w.get(idx["Hips"], 0.0) + (w.get(idx["Spine02"], 0.0) if "Spine02" in idx else 0.0)
            if rest <= 1e-6:
                continue
            hip_w = w.get(idx["Hips"], 0.0)
            sp2_w = w.get(idx["Spine02"], 0.0) if "Spine02" in idx else 0.0
            take = min(add, hip_w + sp2_w)
            scale = take / max(hip_w + sp2_w, 1e-9)
            g_up.add([i], target, "REPLACE")
            g_hip.add([i], hip_w - hip_w * scale, "REPLACE")
            if g_sp2 is not None:
                g_sp2.add([i], sp2_w - sp2_w * scale, "REPLACE")
            n += 1
        changed += n
        out[side] = n
    return dict(changed=int(changed), gain=float(gain), cap=float(cap), per_side=out)


def ensure_group(obj, weights: np.ndarray) -> str:
    obj = _obj(obj)
    g = obj.vertex_groups.get(SMOOTH_GROUP) or obj.vertex_groups.new(name=SMOOTH_GROUP)
    # 기존 값 제거 후 재설정
    g.remove(range(len(obj.data.vertices)))
    for i, w in enumerate(weights):
        if w > 1e-4:
            g.add([i], float(w), "REPLACE")
    return g.name


def apply(obj, arm, factor: float = DEFAULTS["factor"], iterations: int = DEFAULTS["iterations"],
          scale: float = DEFAULTS["scale"], smooth_type: str = DEFAULTS["smooth_type"],
          fade_below_cm: float = DEFAULTS["fade_below_cm"], fade_above_cm: float = DEFAULTS["fade_above_cm"],
          group_weights: np.ndarray | None = None) -> dict:
    """둔근 밴드에 Corrective Smooth 를 건다(이미 있으면 파라미터만 갱신)."""
    obj = _obj(obj)
    if not (0.0 < factor <= 1.0):
        raise ValueError("factor must be in (0, 1]")
    if not (1 <= int(iterations) <= 12):
        raise ValueError("iterations must be 1..12")
    w = group_weights if group_weights is not None else band_weights(obj, fade_below_cm, fade_above_cm)
    gname = ensure_group(obj, w)
    mdf = obj.modifiers.get(MOD_NAME)
    if mdf is None:
        mdf = obj.modifiers.new(MOD_NAME, "CORRECTIVE_SMOOTH")
    mdf.factor = float(factor)
    mdf.iterations = int(iterations)
    mdf.scale = float(scale)
    mdf.smooth_type = smooth_type
    mdf.rest_source = "ORCO"
    mdf.vertex_group = gname
    mdf.use_only_smooth = False
    mdf.use_pin_boundary = False
    # Armature 바로 뒤로 이동
    names = [m.name for m in obj.modifiers]
    tgt = names.index("Armature") + 1 if "Armature" in names else len(names) - 1
    obj.modifiers.move(names.index(MOD_NAME), tgt)
    return dict(modifier=MOD_NAME, group=gname, factor=float(factor), iterations=int(iterations),
                scale=float(scale), smooth_type=smooth_type,
                verts=int((w > 1e-4).sum()), band_max=float(w.max()))
