"""pad_contact — 평면(벤치 패드·매트)에 **닿는 연부(살)를 눌러 퍼뜨리는** 접촉 변형 (공용).

## 왜 (2026-12-02 · 04번 벤치 둔근 접지)
`04B`(5점 접지)에서 둔근 21.1 mm 가 패드 위로 떴다. 원인은 접촉 상수가 아니라 **조형**이다:
사용자 지적("엉덩이가 너무 튀어나옴")으로 v1 조형이 선 자세 둔근 후방돌출을 14.96 → 12.79 cm 로
줄였고(`glute_rework`), 앙와위에서 그 2 cm 가 그대로 **패드와의 간격**이 됐다.
조형을 되돌리면 사용자가 승인한 선 자세 실루엣이 깨지고, 골반을 돌려 앉히면 상배부가 뜬다
(몸의 두 접점이 2 cm 어긋나 있어 회전으로는 동시 접지가 불가능 — `fc04` 실측으로 확인).

실제 살은 뼈처럼 딱딱하지 않다. 체중이 실리면 **닿는 면이 패드에 눌려 납작해지고** 밀린 살이
옆·앞뒤로 퍼진다. 이 모듈이 그 성분만 만든다 — 조형·골격·포즈는 그대로.

## 규칙 (`displace`)
접촉면에서 높이 `d`(mm) 인 정점을 가장 낮은 점(`d_min`) 기준으로

    접촉면(patch)  d ≤ d_min + patch :  Δ = d − settle          (살이 눌려 평평해진 면)
    경계 완충       d ≤ d_min + band  :  Δ = (d_p − settle) · (1 − smooth(t))
    그 밖                             :  0

로 **아래로 눌러** 평평한 접촉면을 만들고, 눌린 부피만큼 접촉 중심에서 **바깥으로**
`spread · Δ` 만큼 밀어 퍼뜨린다(부피 보존 근사).

그 다음 **메시 그래프에서 Δ 를 라플라시안 평탄화**한다(기본 6회). 변위장이 매끈하지 않으면
접촉면 가장자리에 삼각형이 늘어나 '주름/스파이크'로 보인다(`04B` 1차 시도). 평탄화 뒤
가장 깊은 변위를 `d_min − settle` 로 **다시 맞춰** 접지 오차를 보장한다.

- `band`(mm) 밖의 정점은 **0** — 떠 있는 살(04A 의 들린 엉덩이)은 건드리지 않는다.
- 접촉면은 `settle`(mm) 만큼 남긴다 → 메시 관통 0, 접지 오차 = settle.
- 접촉 대상은 이름(정점 그룹)으로 준다 → 벤치(둔근)든 매트(아래팔)든 같은 함수.

## 쓰는 곳
- `render04.py` — 포즈를 적용한 **뒤**(아마추어 베이크) GLUTES 를 패드에 눌러 렌더·실측.
- `fc04/eval04.py` — `predict()` 로 눌린 뒤의 접지 깊이를 순수 numpy 로 예측.
"""
from __future__ import annotations

import numpy as np

DEFAULT = dict(band_mm=60.0, patch_mm=22.0, settle_mm=1.0, spread=0.35,
               smooth_iters=6, smooth_alpha=0.5)


def _smooth01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def heights_mm(z, pad_z_m):
    """정점 z(m) → 패드 위 높이(mm)."""
    return (np.asarray(z, float) - float(pad_z_m)) * 1000.0


def depths(d_mm, d_min_mm, band_mm=None, patch_mm=None, settle_mm=None):
    """패드 위 높이(mm) → 눌릴 깊이 Δ(mm). 접촉면은 평평하게(Δ = d − settle)."""
    cfg = dict(DEFAULT)
    if band_mm is not None:
        cfg["band_mm"] = float(band_mm)
    if patch_mm is not None:
        cfg["patch_mm"] = float(patch_mm)
    if settle_mm is not None:
        cfg["settle_mm"] = float(settle_mm)
    band, patch, settle = cfg["band_mm"], cfg["patch_mm"], cfg["settle_mm"]
    d = np.asarray(d_mm, float)
    d_p = float(d_min_mm) + patch
    out = np.zeros_like(d)
    face = d <= d_p
    out[face] = np.maximum(d[face] - settle, 0.0)
    edge = (~face) & (d < band) & (band > d_p)
    t = (d[edge] - d_p) / max(band - d_p, 1e-6)
    out[edge] = max(d_p - settle, 0.0) * (1.0 - _smooth01(t))
    return out


def smooth_on_graph(dep, edges, mask, iters=6, alpha=0.5, rescale_to=None):
    """변위장을 메시 그래프에서 평탄화 — 접촉면 가장자리의 늘어난 삼각형을 없앤다.

    mask 안의 정점만 갱신하고, 이웃이 mask 밖이면 그 이웃은 0(고정)으로 센다.
    rescale_to 가 주어지면 평탄화 뒤 최대 변위를 그 값으로 다시 맞춘다.
    """
    dep = np.asarray(dep, float).copy()
    mask = np.asarray(mask, bool)
    if len(edges) == 0 or iters <= 0:
        return dep
    e = np.asarray(edges, int)
    a, b = e[:, 0], e[:, 1]
    idx = np.where(mask)[0]
    pos = np.full(len(dep), -1, int)
    pos[idx] = np.arange(len(idx))
    for _ in range(int(iters)):
        acc = np.zeros(len(idx))
        cnt = np.zeros(len(idx))
        ina = pos[a] >= 0
        inb = pos[b] >= 0
        np.add.at(acc, pos[a[ina]], dep[b[ina]])
        np.add.at(cnt, pos[a[ina]], 1.0)
        np.add.at(acc, pos[b[inb]], dep[a[inb]])
        np.add.at(cnt, pos[b[inb]], 1.0)
        nz = cnt > 0
        new = dep.copy()
        new[idx[nz]] = (1.0 - alpha) * dep[idx[nz]] + alpha * (acc[nz] / cnt[nz])
        dep = new
    if rescale_to is not None:
        m = float(dep[mask].max()) if mask.any() else 0.0
        if m > 0:
            dep[mask] *= (float(rescale_to) / m)
    return dep


def displace(co, mask, pad_z_m, band_mm=60.0, patch_mm=22.0, settle_mm=1.0,
             spread=0.35, center_xy=None, edges=None, smooth_iters=6,
             smooth_alpha=0.5):
    """접촉 변형을 계산만 한다 — (새 좌표, 통계). co 는 월드 m, mask 는 bool 배열."""
    co = np.asarray(co, float).copy()
    mask = np.asarray(mask, bool)
    d = heights_mm(co[:, 2], pad_z_m)
    if not mask.any() or float(d[mask].min()) >= band_mm:
        return co, report(co, mask, pad_z_m, co, band_mm, settle_mm)
    d_min = float(d[mask].min())
    sag = max(d_min - settle_mm, 0.0)
    dep = np.where(mask, depths(d, d_min, band_mm, patch_mm, settle_mm), 0.0)
    dep = np.minimum(np.maximum(dep, 0.0), np.maximum(d - settle_mm, 0.0))
    if edges is not None:
        dep = smooth_on_graph(dep, edges, mask, iters=smooth_iters, alpha=smooth_alpha,
                              rescale_to=sag)
    # 평탄화는 가장 깊은 점의 변위를 깎아 간다 → 남은 만큼을 변위장 **모양 그대로** 보충한다
    # (비례 증분이라 매끈함이 유지되고, 가장 깊은 점이 정확히 settle 에 닿는다).
    for _ in range(4):
        h = d - dep
        missing = float(h[mask].min()) - settle_mm
        if missing <= 0.02:
            break
        peak = float(dep[mask].max())
        if peak <= 1e-9:
            break
        dep = dep + missing * (dep / peak)
        dep = np.minimum(dep, np.maximum(d - settle_mm, 0.0))
    out = co.copy()
    out[:, 2] -= dep / 1000.0
    if spread > 0:
        P = co[mask]
        c = np.asarray(center_xy, float) if center_xy is not None else \
            P[np.argmin(d[mask])][:2]
        v = co[:, :2] - c
        n = np.linalg.norm(v, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(n > 1e-6, v / np.maximum(n, 1e-9), 0.0)
        out[:, :2] += u * (spread * dep / 1000.0)[:, None]
    return out, report(co, mask, pad_z_m, out, band_mm, settle_mm)


def report(co0, mask, pad_z_m, co1, band_mm=60.0, settle_mm=1.0):
    """변형 통계 — 검수·시트용 수치."""
    m = np.asarray(mask, bool)
    d0 = heights_mm(np.asarray(co0)[:, 2], pad_z_m)
    d1 = heights_mm(np.asarray(co1)[:, 2], pad_z_m)
    moved = m & (np.abs(d0 - d1) > 1e-4)
    patch = m & (d1 <= settle_mm + 1.0)
    out = dict(n_mask=int(m.sum()), n_moved=int(moved.sum()),
               max_depth_mm=round(float((d0[moved] - d1[moved]).max()), 2) if moved.any() else 0.0,
               gap_before_mm=round(float(d0[m].min()), 2) if m.any() else None,
               gap_after_mm=round(float(d1[m].min()), 2) if m.any() else None,
               band_mm=float(band_mm), settle_mm=float(settle_mm))
    if out["gap_before_mm"] is not None and out["gap_after_mm"] is not None:
        # 접지점이 실제로 내려간 깊이 = 접촉으로 흡수한 살의 두께
        out["sag_mm"] = round(float(out["gap_before_mm"] - out["gap_after_mm"]), 2)
    if patch.any():
        P = np.asarray(co1)[patch][:, :2]
        out["patch_span_mm"] = [round(float(x) * 1000.0, 1)
                                for x in (P[:, 0].max() - P[:, 0].min(),
                                          P[:, 1].max() - P[:, 1].min())]
        out["patch_v"] = int(patch.sum())
    return out


def predict(co, mask, pad_z_m, **kw):
    """눌린 뒤의 접지 통계만 예측(포즈 솔버·테스트용, Blender 불필요)."""
    _out, rep = displace(co, mask, pad_z_m, **kw)
    return rep


# ---------------------------------------------------------------- Blender
def mask_by_groups(mesh_obj, names, thr=0.35):
    """정점 그룹 이름들 → bool 마스크 (Blender)."""
    idx = {g.name: g.index for g in mesh_obj.vertex_groups}
    want = {idx[n] for n in names if n in idx}
    if not want:
        return np.zeros(len(mesh_obj.data.vertices), bool)
    return np.array([any(g.group in want and g.weight > thr for g in v.groups)
                     for v in mesh_obj.data.vertices], bool)


def edges_of(mesh_obj):
    """메시 에지 배열 (N, 2)."""
    me = mesh_obj.data
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def apply(mesh_obj, names, pad_z_m, band_mm=60.0, patch_mm=22.0, settle_mm=1.0,
          spread=0.35, center_xy=None, apply_armature=True, smooth_iters=6,
          smooth_alpha=0.5, verbose=True):
    """(Blender) 포즈가 적용된 메시의 `names` 부위를 패드에 눌러 **베이크**한다.

    아마추어 모디파이어를 먼저 적용해야 정점 좌표가 '지금 자세'가 된다.
    반환: report dict.
    """
    import bpy
    from mathutils import Vector

    if apply_armature:
        bpy.context.view_layer.objects.active = mesh_obj
        for m in list(mesh_obj.modifiers):
            if m.type == "ARMATURE":
                bpy.ops.object.modifier_apply(modifier=m.name)
    mask = mask_by_groups(mesh_obj, names)
    edges = edges_of(mesh_obj)
    mw = np.array(mesh_obj.matrix_world, float)
    co = np.array([(mw @ np.append(np.array(v.co, float), 1.0))[:3]
                   for v in mesh_obj.data.vertices], float)
    out, rep = displace(co, mask, pad_z_m, band_mm=band_mm, patch_mm=patch_mm,
                        settle_mm=settle_mm, spread=spread, center_xy=center_xy,
                        edges=edges, smooth_iters=smooth_iters, smooth_alpha=smooth_alpha)
    Minv = np.array(mesh_obj.matrix_world.inverted(), float)
    moved = np.linalg.norm(out - co, axis=1) > 1e-7
    for v in mesh_obj.data.vertices:
        if moved[v.index]:
            v.co = Vector(tuple(float(c) for c in (Minv @ np.append(out[v.index], 1.0))[:3]))
    mesh_obj.data.update()
    if verbose:
        print("PAD_CONTACT", rep, flush=True)
    return rep
