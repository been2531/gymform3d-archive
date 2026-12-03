"""glute_rework — Grab3D 공용 베이스 둔근의 **조형(메쉬) + 스키닝 웨이트 근본 수정**.

기존 `glute_deform.py`(셰이프키 + 드라이버로 억지 압축, 사용자 반려)와 달리
여기서는 ① 정점 좌표를 실제로 다시 조형하고 ② 웨이트를 다시 칠해 둔근 오버행을 없앤다.
셰이프키·드라이버·Corrective Smooth 같은 '런타임 땜질'은 쓰지 않는다.

## 원인 (fc03/probe2.py, probe_w.py 실측 · 2026-12-02)

- 둔근 밴드는 z 86~102 cm, 즉 **16 cm 폭**에 걸쳐 Hips 0.42 → 0.99 로 번진다
  (볼기주름 z 86~88 에서 1 cm 당 0.15 씩 급락). 고관절에서 13 cm 떨어진 표면이
  134° 회전을 절반씩 섞으면 그 띠가 '커튼'처럼 늘어나 03B 삼각형 면적비 mean 1.67 / p90 2.78 / max 5.4.
- 03B 둔근 최후방 23.15 cm 중 **20.94 cm 는 골반 강체 회전(58.3°)** 이 만든다. 즉 조형(선 자세 14.96 cm)이
  굽힌 자세에서 그대로 '공'으로 들려 올라간다 → 볼륨 자체를 줄여야 한다.

## 수정

1. `sculpt()` — 선 자세 둔근 뒤면을 **목표 외피(envelope)** 로 깎는다.
   - 목표: 정점 z 92 cm 13.3 cm(기존 15.0) · z 100 11.2(13.5) · z 104 9.4(11.4) · z 106 8.8(9.7)
   - 가우시안/부드러운 포락선이라 muscle island 경계에 단차가 생기지 않는다(정점 간 상대 위치만 줄어든다).
   - 측면(|x| 15~22)도 0.6 cm 눌러 '옆으로 부푼 공'을 편다.
2. `reweight()` — 둔근 밴드의 혼합 구간을 **볼기주름 아래로 내리고** 대퇴 추종을 늘린다.
   굽힐 때 둔근 덩어리가 골반에 매달려 뒤로 뜨지 않고 대퇴와 함께 말려 들어간다.
3. `metrics()` — 03B 삼각형 면적비·후방돌출·주름 깊이를 수치로 남긴다.

## 사용

    import glute_rework as GRW
    GRW.sculpt(mesh, **cfg["sculpt"])
    GRW.reweight(mesh, arm, **cfg["weights"])
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 기본 파라미터
# z(cm) → 목표 후방 외피 y(cm). 기존 실측값은 아래 CUR 대조용.
ENVELOPE = [
    (80.0, 8.5), (82.0, 9.7), (84.0, 10.6), (86.0, 11.4), (88.0, 12.0),
    (90.0, 12.4), (92.0, 12.6), (94.0, 12.5), (96.0, 12.1), (98.0, 11.5),
    (100.0, 10.8), (102.0, 10.0), (104.0, 9.3), (106.0, 8.7), (108.0, 8.3),
]
CUR_PUBLISHED = {  # 기존 실측(probe_w.py) — 시트에 Before 수치로 쓴다
    84: 12.2, 86: 13.5, 88: 14.4, 90: 14.9, 92: 15.0, 94: 14.9, 96: 14.6,
    98: 14.2, 100: 13.5, 102: 12.5, 104: 11.4, 106: 9.7,
}

DEFAULT_SCULPT = dict(
    alpha=1.8,          # 전체 배율(마스크로 줄어든 양을 보상)
    y_start=3.0,        # 후방 마스크가 서기 시작하는 y(cm)
    y_full=7.0,         # 완전 적용 y
    z_lo=76.0, z_hi=110.0,   # z 페이드 (이 밖은 0)
    z_fade=4.5,
    lat_in=6.0,         # |x| 마스크 상승 구간
    lat_out=26.0,       # |x| 마스크 소멸 구간
    side_press=1.0,     # 측면 |x|>14 구간 추가 압입(cm)
    side_from=14.0, side_to=22.0,
    crease=0.45,        # 볼기주름(z 84~87) 추가 압입(cm)
    crease_z=85.5, crease_sig=1.8,
)

DEFAULT_WEIGHTS = dict(
    # z → 대퇴(UpLeg) 쪽 웨이트 비율. 'anchor'는 골반 고정, 'follow'는 대퇴 추종.
    mode="follow",
    blend=1.0,          # 기존 → 목표 보간 비율
)

PROFILES = {
    # 굽힐 때 둔근 덩어리가 대퇴와 함께 말려 들어가게(해부학: 기시부는 골반, 정지부는 대퇴)
    "follow": [(78.0, 0.96), (82.0, 0.90), (85.0, 0.74), (88.0, 0.56), (91.0, 0.36),
               (94.0, 0.18), (97.0, 0.07), (101.0, 0.02), (108.0, 0.0)],
    # 골반 고정 위주(덩어리가 뒤에 남는다) — 비교용
    "anchor": [(78.0, 0.95), (82.0, 0.88), (85.0, 0.55), (87.0, 0.25), (90.0, 0.10),
               (94.0, 0.04), (100.0, 0.01), (108.0, 0.0)],
    # 중간 — 볼기주름 바로 위까지는 골반, 아래로는 대퇴
    "tuck": [(78.0, 0.96), (82.0, 0.88), (84.0, 0.70), (86.0, 0.45), (88.0, 0.28),
             (90.0, 0.18), (94.0, 0.08), (100.0, 0.02), (108.0, 0.0)],
    # 기본값(현행) 근사 — 대조군
    "stock": [(78.0, 0.95), (82.0, 0.85), (86.0, 0.58), (88.0, 0.38), (90.0, 0.26),
              (94.0, 0.14), (98.0, 0.06), (102.0, 0.02), (108.0, 0.0)],
}

GLUTE_GROUP = "GLUTES"


# ---------------------------------------------------------------- 공용 유틸
def _mesh(obj):
    if getattr(obj, "type", None) != "MESH":
        raise TypeError("mesh OBJECT required")
    return obj


def coords_cm(obj):
    mw = obj.matrix_world
    return np.array([mw @ v.co for v in obj.data.vertices]) * 100.0


def weights_of(obj):
    idx = {g.name: g.index for g in obj.vertex_groups}
    W = [dict() for _ in range(len(obj.data.vertices))]
    for v in obj.data.vertices:
        for g in v.groups:
            if g.weight > 1e-5:
                W[v.index][g.group] = g.weight
    return idx, W


def _env(z):
    """목표 외피 y(cm) — ENVELOPE 선형 보간."""
    zs = np.array([p[0] for p in ENVELOPE])
    ys = np.array([p[1] for p in ENVELOPE])
    return np.interp(z, zs, ys)


def _smooth(x, a, b):
    """a→b 구간 smoothstep(0→1). a==b 이면 계단."""
    if b == a:
        return (x >= b).astype(np.float64)
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _softpos(x, k=0.6):
    """부드러운 양수부 — 경계에서 단차 없이 0 에 붙는다."""
    return 0.5 * (x + np.sqrt(x * x + k * k)) - 0.5 * k


# ---------------------------------------------------------------- 1. 조형
def sculpt(obj, **kw):
    """둔근 뒤면을 목표 외피까지 깎는다(정점 이동·베이크)."""
    _mesh(obj)
    cfg = dict(DEFAULT_SCULPT)
    cfg.update(kw)
    me = obj.data
    co = coords_cm(obj)                     # cm
    x, y, z = co[:, 0], co[:, 1], co[:, 2]

    # 후방 마스크 — 뒤쪽 표면만. 앞허벅지·복부는 0.
    m_y = _smooth(y, cfg["y_start"], cfg["y_full"])
    # z 페이드 — 볼기 위(허리)와 아래(허벅지)로 자연스럽게
    m_z = _smooth(z, cfg["z_lo"], cfg["z_lo"] + cfg["z_fade"]) * \
          (1.0 - _smooth(z, cfg["z_hi"] - cfg["z_fade"], cfg["z_hi"]))
    # 좌우 마스크 — 가운데(둔부틈새)부터 옆구리까지
    ax = np.abs(x)
    m_x = _smooth(ax, 0.0, cfg["lat_in"]) * (1.0 - _smooth(ax, cfg["lat_out"] - 6.0, cfg["lat_out"]))

    # 남는 양 = 현재 y - 목표 y (양수면 뒤로 튀어나온 것)
    over = _softpos(y - _env(z), 0.55)
    press = cfg["alpha"] * over * m_y * m_z * m_x

    # 측면 추가 압입(|x| 큰 옆구리)
    lat_press = cfg["side_press"] * _smooth(ax, cfg["side_from"], cfg["side_to"]) * \
        (1.0 - _smooth(ax, cfg["lat_out"] - 4.0, cfg["lat_out"])) * m_y * m_z
    press = press + lat_press

    # 볼기주름을 조금 더 조여 '접힘선'을 만든다
    gz = np.exp(-0.5 * ((z - cfg["crease_z"]) / cfg["crease_sig"]) ** 2)
    press = press + cfg["crease"] * gz * m_y * m_x

    d = np.zeros_like(co)
    d[:, 1] = -press
    d[:, 0] = -np.sign(x) * lat_press * 0.55

    # cm → 오브젝트 로컬 단위(월드 스케일 역적용). 회전은 없다고 가정하지 않고 3x3 역행렬을 쓴다.
    from mathutils import Vector
    Minv = np.array(obj.matrix_world.inverted().to_3x3())
    d_local = (Minv @ (d / 100.0).T).T
    for v in me.vertices:
        i = v.index
        v.co = v.co + Vector(tuple(float(c) for c in d_local[i]))
    me.update()
    return dict(moved=int((np.linalg.norm(d, axis=1) > 1e-4).sum()),
                max_cm=round(float(np.linalg.norm(d, axis=1).max()), 3),
                mean_cm=round(float(np.linalg.norm(d, axis=1).mean()), 3))


# ---------------------------------------------------------------- 2. 웨이트
def reweight(obj, arm, mode="follow", blend=1.0, zone=None, feather=4.0):
    """둔근 밴드의 Hips↔UpLeg 혼합을 다시 칠한다.

    zone: (z_lo, z_hi, y_min, x_max) 공간 마스크 — 그룹이 아니라 **위치** 기준이라
    근육 섬 구분 없이 같은 띠를 같은 규칙으로 처리한다(섬 사이 단차 없음).
    feather: 경계 페도(cm) — 리웨이트된 정점과 그 옆 정점 사이에 변형 단차가 생기지 않도록
    목표값을 smoothstep 으로 섞는다.
    """
    _mesh(obj)
    idx, W = weights_of(obj)
    if zone is None:
        zone = (76.0, 104.0, 2.0, 22.0)
    z_lo, z_hi, y_min, x_max = zone
    prof = PROFILES[mode] if isinstance(mode, str) else mode
    pz = np.array([p[0] for p in prof], float)
    pu = np.array([p[1] for p in prof], float)

    bone = {n: idx[n] for n in ("Hips", "LeftUpLeg", "RightUpLeg") if n in idx}
    if len(bone) < 3:
        raise RuntimeError(f"expected Hips/LeftUpLeg/RightUpLeg groups, have {list(bone)}")

    co = coords_cm(obj)
    me = obj.data
    f = max(float(feather), 1e-3)
    touched = 0
    for v in me.vertices:
        i = v.index
        x, y, z = co[i]
        mz = _smooth(z, z_lo, z_lo + f) * (1.0 - _smooth(z, z_hi - f, z_hi))
        my = _smooth(y, y_min, y_min + f)
        mx = 1.0 - _smooth(abs(x), x_max - f, x_max)
        m = mz * my * mx * blend
        if m <= 1e-4:
            continue
        u_now = W[i].get(bone["LeftUpLeg"], 0.0) + W[i].get(bone["RightUpLeg"], 0.0)
        h_now = W[i].get(bone["Hips"], 0.0)
        base = u_now + h_now
        if base <= 1e-6:      # 이 구역에서 골반·대퇴에 전혀 안 물린 정점은 건드리지 않는다
            continue
        u_tgt = float(np.interp(z, pz, pu)) * base
        u_new = (1.0 - m) * u_now + m * u_tgt
        h_new = base - u_new
        # 좌우 배분: 기존 비율 유지, 없으면 x 부호
        lr = (W[i].get(bone["LeftUpLeg"], 0.0), W[i].get(bone["RightUpLeg"], 0.0))
        s = lr[0] + lr[1]
        if s > 1e-6:
            frac = lr[0] / s
        else:
            frac = 1.0 if x >= 0 else 0.0
        for name in ("Hips", "LeftUpLeg", "RightUpLeg"):
            g = obj.vertex_groups[name]
            if name == "Hips":
                val = h_new
            elif name == "LeftUpLeg":
                val = u_new * frac
            else:
                val = u_new * (1.0 - frac)
            if val <= 1e-6:
                try:
                    g.remove([i])
                except RuntimeError:
                    pass
            else:
                g.add([i], val, "REPLACE")
        touched += 1
    me.update()
    return dict(touched=touched, mode=mode if isinstance(mode, str) else "custom", blend=blend)


# ---------------------------------------------------------------- 3. 지표
def zone_mask(obj, thr=0.05):
    idx, W = weights_of(obj)
    gi = idx.get(GLUTE_GROUP)
    return np.array([W[i].get(gi, 0.0) > thr for i in range(len(obj.data.vertices))]), W, idx


def metrics(obj, rest, pose, mask=None):
    """rest/pose(cm) 좌표 → 둔근 후방돌출·면적비·주름 지표."""
    me = obj.data
    me.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in me.loop_triangles])
    if mask is None:
        mask, _, _ = zone_mask(obj)
    out = {}
    out["rest_ymax_cm"] = round(float(rest[mask, 1].max()), 2)
    out["pose_ymax_cm"] = round(float(pose[mask, 1].max()), 2)
    um = rest[mask]
    out["rest_apex_z"] = round(float(um[np.argmax(um[:, 1]), 2]), 1)

    def areas(P):
        a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

    a0, a1 = areas(rest), areas(pose)
    gtri = mask[tri].all(1)
    r = a1[gtri] / np.maximum(a0[gtri], 1e-9)
    out["area_mean"] = round(float(r.mean()), 3)
    out["area_p90"] = round(float(np.percentile(r, 90)), 3)
    out["area_max"] = round(float(r.max()), 3)
    out["area_p10"] = round(float(np.percentile(r, 10)), 3)
    out["area_min"] = round(float(r.min()), 3)
    out["tris"] = int(gtri.sum())
    return out
