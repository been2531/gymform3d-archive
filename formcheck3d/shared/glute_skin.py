"""glute_skin — 겹친 둔근 섬(24조각)을 **하나의 연속 외피**로 만든다 (v3, 2026-12-02).

## 왜
v2 의 `align_islands()` 는 섬별 DC 오프셋만 지워 '판' 단차를 4.5 mm 까지 줄였지만,
① 섬마다 곡률·법선이 달라 판이 겹친 결이 남고 ② 섬 테두리가 0.2~1.6 mm 벌어진 채
열린 경계(1016 에지)로 남아 03B 확대 컷에서 검은 틈·판 선으로 보였다.

## 방법 (정점 이동 + 용접, 토폴로지 유지)
1. `project_envelope()` — 고관절 중심 **구면 격자**(방위 1°·고도 1°)에 반경장 r(θ,φ)을
   모아 가우시안 스무딩한 뒤, 둔근 정점을 그 매끈한 외피로 **방사 투영**한다(±clamp).
   섬별 오프셋이 아니라 **모든 섬이 같은 곡면 위**에 놓이므로 판 단차가 사라진다.
   큰 형상(둔근 질량·볼기주름)은 스무딩 커널보다 크므로 유지된다.
2. `weld_seams()` — 서로 다른 섬의 경계 정점이 `snap_mm` 안에 있으면 **중점으로 모은 뒤**
   그 정점들만 `remove_doubles` 로 **용접**한다. 24조각 → 1개 연결 외피.
   UV(루프 단위)·재질·GLUTES 마스크는 그대로, 웨이트는 용접 시 평균.
3. `report()` — 열린 경계 수·연결 요소 수·판 단차·반경 거칠기를 수치로 남긴다(검수용).

둔근 마스크(GLUTES 가중 > `W_MIN`) 밖 정점은 **한 개도 움직이지 않는다**.
"""
from __future__ import annotations

import math

import numpy as np

W_MIN = 0.25                  # 둔근 정점 판정 (기존 align_islands 와 동일)
PARAMS = dict(
    bin_deg=1.0,              # 구면 격자 해상도
    sigma_deg=1.2,            # 반경장 스무딩 σ (약 2~3 cm)
    clamp_cm=0.45,            # 정점 1개 이동 상한
    snap_mm=1.8,              # 경계 정점을 모으는 거리
    weld_mm=0.55,             # 용접 거리
    snap_it=4,                # 경계 정점 수축 반복
)


# ---------------------------------------------------------------- 순수 수학 (pytest)
def gauss_kernel1d(sigma, truncate=3.0):
    """1D 가우시안 커널(합 1)."""
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    rad = max(1, int(round(truncate * sigma)))
    x = np.arange(-rad, rad + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def smooth_grid(g, sigma, valid=None):
    """2D 격자를 σ(칸) 만큼 가우시안 블러.

    valid 를 주면 **정규화 컨볼루션** — 유효 칸만으로 가중 평균을 낸다(빈 칸이 값을 끌어내리지 않는다).
    sigma<=0 이면 항등.
    """
    if sigma <= 0:
        return g.copy()
    k = gauss_kernel1d(sigma)
    rad = len(k) // 2

    def _blur(a):
        out = a.copy()
        for axis in (0, 1):
            pad = [(rad, rad) if i == axis else (0, 0) for i in range(2)]
            p = np.pad(out, pad, mode="edge")
            acc = np.zeros_like(out)
            for n, w in enumerate(k):
                sl = [slice(None), slice(None)]
                sl[axis] = slice(n, n + out.shape[axis])
                acc += w * p[tuple(sl)]
            out = acc
        return out

    if valid is None:
        return _blur(g)
    wgt = _blur(valid.astype(float))
    num = _blur(g * valid)
    out = np.zeros_like(g)
    nz = wgt > 1e-9
    out[nz] = num[nz] / wgt[nz]
    return out


def fill_grid(g, valid, max_it=400):
    """빈 칸을 이웃 평균으로 채운다(유효 칸이 모두 이어져 있다고 가정)."""
    out = g.copy()
    ok = valid.copy()
    if not ok.any():
        return out
    for _ in range(max_it):
        if ok.all():
            break
        p = np.pad(out, 1, mode="edge")
        o = np.pad(ok, 1, mode="constant", constant_values=False)
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                acc += p[1 + dy:1 + dy + out.shape[0], 1 + dx:1 + dx + out.shape[1]] \
                    * o[1 + dy:1 + dy + out.shape[0], 1 + dx:1 + dx + out.shape[1]]
                cnt += o[1 + dy:1 + dy + out.shape[0], 1 + dx:1 + dx + out.shape[1]]
        new = ~ok & (cnt > 0)
        out[new] = acc[new] / cnt[new]
        ok |= new
    return out


def bilinear(g, az, el, bin_deg):
    """격자 g[az][el] 를 (az, el) 도 단위 좌표에서 쌍선형 보간."""
    na, ne = g.shape
    fa = np.clip((az + 180.0) / bin_deg - 0.5, 0, na - 1)
    fe = np.clip((el + 90.0) / bin_deg - 0.5, 0, ne - 1)
    a0 = np.floor(fa).astype(int)
    e0 = np.floor(fe).astype(int)
    a1 = np.minimum(a0 + 1, na - 1)
    e1 = np.minimum(e0 + 1, ne - 1)
    ta = fa - a0
    te = fe - e0
    return (g[a0, e0] * (1 - ta) * (1 - te) + g[a1, e0] * ta * (1 - te)
            + g[a0, e1] * (1 - ta) * te + g[a1, e1] * ta * te)


def radius_grid(az_deg, el_deg, r, bin_deg=1.0, sigma_deg=1.2):
    """정점 (az, el, r) → 매끈한 반경 격자 R(az, el)."""
    na = int(round(360.0 / bin_deg))
    ne = int(round(180.0 / bin_deg))
    ia = np.clip(((az_deg + 180.0) / bin_deg).astype(int), 0, na - 1)
    ie = np.clip(((el_deg + 90.0) / bin_deg).astype(int), 0, ne - 1)
    acc = np.zeros((na, ne))
    cnt = np.zeros((na, ne))
    np.add.at(acc, (ia, ie), r)
    np.add.at(cnt, (ia, ie), 1.0)
    valid = cnt > 0
    mean = np.zeros_like(acc)
    mean[valid] = acc[valid] / cnt[valid]
    filled = fill_grid(mean, valid)
    return smooth_grid(filled, sigma_deg / bin_deg, valid=None), valid


# ---------------------------------------------------------------- Blender
def _scene_objs(mesh_obj):
    sc = mesh_obj.users_scene[0]
    arm = [o for o in sc.objects if o.type == "ARMATURE"][0]
    return arm


def hip_centers(arm):
    """고관절 중심(cm) — 본 head 를 월드로. (단위 자동: head_local 이 m/cm 혼용)"""
    mw = arm.matrix_world
    out = {}
    for s in ("Left", "Right"):
        v = mw @ arm.data.bones[f"{s}UpLeg"].head_local
        out[s] = np.array([v.x, v.y, v.z]) * 100.0
    # 좌표계가 m 로 들어오면 cm 로 (몸 키 기준)
    if out["Left"][2] < 10.0:
        out = {k: v * 100.0 for k, v in out.items()}
    return out


def glute_mask(mesh_obj, w_min=W_MIN):
    idx = {g.name: g.index for g in mesh_obj.vertex_groups}
    gi = idx["GLUTES"]
    w = np.zeros(len(mesh_obj.data.vertices))
    for v in mesh_obj.data.vertices:
        for g in v.groups:
            if g.group == gi:
                w[v.index] = g.weight
    return w > w_min, w


def _coords_cm(mesh_obj):
    mw = mesh_obj.matrix_world
    return np.array([mw @ v.co for v in mesh_obj.data.vertices]) * 100.0


def project_envelope(mesh_obj, **kw):
    """둔근 정점을 매끈한 구면 반경 외피로 방사 투영. 반환: 통계 dict."""
    cfg = dict(PARAMS)
    cfg.update(kw)
    arm = _scene_objs(mesh_obj)
    C = hip_centers(arm)
    co = _coords_cm(mesh_obj)
    mask, w = glute_mask(mesh_obj)
    new = co.copy()
    side_of = np.where(co[:, 0] >= 0, "Left", "Right")
    stats = {}
    for s in ("Left", "Right"):
        sel = mask & (side_of == s)
        if not sel.any():
            continue
        d = co[sel] - C[s]
        r = np.linalg.norm(d, axis=1)
        u = d / np.maximum(r, 1e-9)[:, None]
        el = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
        az = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
        g, valid = radius_grid(az, el, r, cfg["bin_deg"], cfg["sigma_deg"])
        R = bilinear(g, az, el, cfg["bin_deg"])
        delta = np.clip(R - r, -cfg["clamp_cm"], cfg["clamp_cm"])
        new[sel] = co[sel] + u * delta[:, None]
        stats[s] = dict(n=int(sel.sum()), bins=int(valid.sum()),
                        mean_cm=round(float(np.abs(delta).mean()), 3),
                        max_cm=round(float(np.abs(delta).max()), 3))
    moved = mask & (np.linalg.norm(new - co, axis=1) > 1e-6)
    Mi = np.array(mesh_obj.matrix_world.inverted().to_3x3())
    from mathutils import Vector
    dloc = (Mi @ ((new - co) / 100.0).T).T
    for v in mesh_obj.data.vertices:
        if moved[v.index]:
            v.co = v.co + Vector(tuple(float(c) for c in dloc[v.index]))
    mesh_obj.data.update()
    stats["moved"] = int(moved.sum())
    return stats


def weld_seams(mesh_obj, **kw):
    """섬 경계 정점을 모아 용접 → 24조각을 1개 외피로. 반환: 통계 dict."""
    import bmesh
    from mathutils import Vector, kdtree

    cfg = dict(PARAMS)
    cfg.update(kw)
    me = mesh_obj.data
    mask, _ = glute_mask(mesh_obj)
    co = _coords_cm(mesh_obj)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    # 연결 요소(섬)
    parent = list(range(len(bm.verts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for e in bm.edges:
        a, b = find(e.verts[0].index), find(e.verts[1].index)
        if a != b:
            parent[b] = a
    roots = np.array([find(i) for i in range(len(bm.verts))])

    bverts = sorted({v.index for e in bm.edges if e.is_boundary
                     for v in e.verts if mask[v.index]})
    if not bverts:
        bm.free()
        return dict(boundary_verts=0, merged=0, shells_before=0, shells_after=0)
    shells_before = len({int(roots[i]) for i in np.where(mask)[0]})

    kd = kdtree.KDTree(len(bverts))
    for n, i in enumerate(bverts):
        kd.insert(Vector(co[i]), n)
    kd.balance()
    partners = {i: [] for i in bverts}
    for i in bverts:
        for (_p, n, dist) in kd.find_range(Vector(co[i]), cfg["snap_mm"] / 10.0):
            j = bverts[n]
            if j <= i or roots[j] == roots[i]:
                continue
            partners[i].append(j)
            partners[j].append(i)

    # 경계 정점을 이웃과의 중점으로 수축(같은 섬·다른 섬 모두) — 틈을 먼저 닫는다
    for _ in range(int(cfg["snap_it"])):
        upd = {}
        for i in bverts:
            if partners[i]:
                js = partners[i] + [i]
                upd[i] = co[js].mean(0)
        if not upd:
            break
        for i, p in upd.items():
            co[i] = p
        # 중점 이동을 실제 정점으로
        Mi = np.array(mesh_obj.matrix_world.inverted().to_3x3())
        for i in upd:
            v = bm.verts[i]
            cur = np.array([*(mesh_obj.matrix_world @ v.co)]) * 100.0
            v.co = v.co + Vector(tuple(float(c) for c in Mi @ ((co[i] - cur) / 100.0)))

    # 서로 다른 섬끼리 붙은 정점만 용접
    pair_verts = sorted({i for i in bverts if any(roots[j] != roots[i] for j in partners[i])}
                        | {j for i in bverts for j in partners[i] if roots[j] != roots[i]})
    n_v0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=[bm.verts[i] for i in pair_verts],
                             dist=cfg["weld_mm"] / 10.0)
    bm.verts.ensure_lookup_table()
    n_v1 = len(bm.verts)
    bm.to_mesh(me)
    bm.free()
    me.update()

    mask2, _ = glute_mask(mesh_obj)
    shells = _shells(mesh_obj, mask2)
    return dict(boundary_verts=len(bverts), pair_verts=len(pair_verts),
                welded=int(n_v0 - n_v1),
                shells_before=shells_before, shells_after=shells,
                verts_before=n_v0, verts=n_v1)


def _shells(mesh_obj, mask):
    import numpy as np
    me = mesh_obj.data
    parent = list(range(len(me.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for e in me.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        if a != b:
            parent[b] = a
    ids = np.where(mask)[0]
    return len({find(int(i)) for i in ids})


def report(mesh_obj, sample_cm=0.8):
    """검수 수치: 열린 경계·경계 고리·섬 수·에지 단차·반경 거칠기."""
    import bmesh
    from mathutils import Vector, kdtree
    arm = _scene_objs(mesh_obj)
    C = hip_centers(arm)
    co = _coords_cm(mesh_obj)
    mask, _ = glute_mask(mesh_obj)
    ids = np.where(mask)[0]
    side_of = np.where(co[:, 0] >= 0, "Left", "Right")
    r = np.zeros(len(co))
    for s in ("Left", "Right"):
        sel = side_of == s
        r[sel] = np.linalg.norm(co[sel] - C[s], axis=1)
    kd = kdtree.KDTree(len(ids))
    for n, i in enumerate(ids):
        kd.insert(Vector(co[i]), n)
    kd.balance()
    rough = []
    cross = []
    for i in ids:
        vals = []
        for (_p, n, d) in kd.find_range(Vector(co[i]), sample_cm):
            j = ids[n]
            if j == i:
                continue
            vals.append(r[j])
        if len(vals) > 3:
            rough.append(abs(r[i] - float(np.mean(vals))) * 10.0)
    rough = np.array(rough) if rough else np.zeros(1)
    # 판 단차: 4 mm 안에 있는 이웃과의 반경 차 최대 (부드러운 표면이면 < 0.5 mm)
    for i in ids:
        best = 0.0
        for (_p, n, d) in kd.find_range(Vector(co[i]), 0.25):
            j = ids[n]
            if j != i:
                best = max(best, abs(r[i] - r[j]) * 10.0)
        cross.append(best)
    cross = np.array(cross) if cross else np.zeros(1)
    # 에지 단차 — 실제로 이어진 두 정점의 반경 차 (판이 겹치면 여기서 크게 벌어진다)
    edge_step = []
    for e in mesh_obj.data.edges:
        a, b = e.vertices
        if mask[a] and mask[b]:
            edge_step.append(abs(r[a] - r[b]) * 10.0)
    edge_step = np.array(edge_step) if edge_step else np.zeros(1)
    loops = boundary_loops(mesh_obj, mask)
    return dict(
        verts=int(mask.sum()),
        boundary_edges=_boundary_edges(mesh_obj, mask),
        boundary_loops=loops,
        shells=_shells(mesh_obj, mask),
        rough_p50=round(float(np.percentile(rough, 50)), 2),
        rough_p90=round(float(np.percentile(rough, 90)), 2),
        edge_step_p50=round(float(np.percentile(edge_step, 50)), 2),
        edge_step_p99=round(float(np.percentile(edge_step, 99)), 2),
        edge_step_max=round(float(edge_step.max()), 2),
        step_p50=round(float(np.percentile(cross, 50)), 2),
        step_p99=round(float(np.percentile(cross, 99)), 2),
        step_max=round(float(cross.max()), 2),
    )


def boundary_loops(mesh_obj, mask):
    """열린 경계 고리 길이 목록(큰 고리 = 외곽 둘레, 작은 고리 = 속 틈)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    adj = {}
    for e in bm.edges:
        if e.is_boundary and mask[e.verts[0].index] and mask[e.verts[1].index]:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    seen = set()
    loops = []
    for start in adj:
        if start in seen:
            continue
        stack = [start]
        n = 0
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            n += 1
            stack.extend(w for w in adj[v] if w not in seen)
        loops.append(n)
    bm.free()
    return sorted(loops, reverse=True)[:12]


def _boundary_edges(mesh_obj, mask):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    n = sum(1 for e in bm.edges if e.is_boundary and mask[e.verts[0].index]
            and mask[e.verts[1].index])
    bm.free()
    return n
