"""hand_deform — 손가락이 통째로 뻣뻣한 `human-muscles` GLB 의 손을 **연속 변형장**으로 말아준다.

[v3 주의] 2026-11-30 확대 검수 결과, 이 변형장은 이 모델에서 손가락을 판처럼 뭉개고 엄지를 뾰족하게
튀어나오게 만든다(프리셋·fan 3종 비교 촬영). 공용 리그 rev.3 부터 **열린 손(스쿼트 팔 자세 등)에는 적용하지 않고
모델 rest 손을 그대로 쓴다** — 손바닥 방향은 pose_bl 의 fore_roll(전완 회내)로 바꾼다.
주먹·바 그립처럼 손가락을 실제로 닫아야 하는 컷에서만 프리셋을 써 보고, 그때도 확대 검수 필수.

본/가중치 대신, 손가락 축을 따라가는 2D 관절 체인(MCP·PIP·DIP)을 정점마다 정의해
부드럽게 회전시킨다. 회전량이 정점마다 smoothstep 으로 번지므로 피부가 찢어지거나
겹치지 않고 종이를 말듯 자연스럽게 굽는다. 손은 `{side}Hand` 본 하나에 100% 묶여 있으므로
rest 상태에서 변형해 두면 어떤 자세에서도 손과 함께 움직인다.

    hand_deform.apply(mesh, "Left", preset="soft_curl")

프리셋: relaxed_open / soft_curl / squat_relaxed / light_fist / bar_grip
"""
from __future__ import annotations

import math

import numpy as np

# 왼손 기준 손 프레임 (실측)
F = np.array([0.36, -0.18, -0.91], float)
F /= np.linalg.norm(F)
N = np.array([0.38, 0.93, -0.01], float)     # 손등 법선 — 손바닥 쪽은 -N
N /= np.linalg.norm(N)
W = np.cross(F, N)
W /= np.linalg.norm(W)

L_REF = 19.7                       # 손목 → 중지 끝 (cm)
SPLIT = (0.60, 0.775, 0.90)        # MCP · PIP · DIP
THUMB_DIR = np.array([0.68, -0.52, -0.50], float)
THUMB_DIR /= np.linalg.norm(THUMB_DIR)
L_THUMB = 13.5
THUMB_SPLIT = (0.58, 0.79)

PRESETS = {
    #              MCP  PIP  DIP   엄지MCP 엄지PIP
    "relaxed_open": (8, 10, 4, 6, 8),
    "soft_curl": (22, 26, 10, 10, 12),
    "squat_relaxed": (34, 44, 16, 16, 20),
    "light_fist": (54, 70, 30, 26, 32),
    "bar_grip": (70, 86, 26, 36, 44),
    "soft_not": (24, 30, 12, 0, 0),      # 엄지 변형 없음(모델 엄지는 rest 가 자연스럽다)
    "fist_not": (54, 70, 30, 0, 0),
    "squat_not": (42, 54, 20, 0, 0),
    "squat2": (46, 58, 24, 0, 0),
    "squat3": (34, 44, 16, 0, 0),        # 01 최종: 스쿼트 밸런스용 가볍게 쥔 손
}


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _rot2(pts, pivot, ang):
    ang = np.asarray(ang, float)
    c, s = np.cos(ang), np.sin(ang)
    if c.ndim == 1:
        c, s = c[:, None], s[:, None]
    d = pts - pivot
    return np.stack([d[:, 0] * c[:, 0] - d[:, 1] * s[:, 0], d[:, 0] * s[:, 0] + d[:, 1] * c[:, 0]], 1) + pivot


def curl_points(s, h, angles, joints, band):
    """(s, h) 점들을 관절 체인으로 굽힌다. joints 는 정점별 위치 배열(관절 위치가 손가락마다 다르다).
    각 관절 회전량은 s 로 부드럽게 번지고, 관절 너머는 강체 회전이라 손끝이 벌어지지 않는다."""
    n = len(s)
    q = np.stack([s, h], 1)
    jp, cum = [], []
    for k, js in enumerate(joints):
        p = np.stack([np.broadcast_to(np.asarray(js, float), (n,)), np.zeros(n)], 1)
        for m in range(k):
            p = _rot2(p, jp[m], cum[m])
        jp.append(p)
        ang = angles[k] * smoothstep(np.asarray(js, float) - band, np.asarray(js, float) + band * 0.6, s)
        cum.append(ang)
        q = _rot2(q, p, ang)
    return q[:, 0], q[:, 1]


TMASK = True


def apply(mesh, side="Left", preset="soft_curl", scale=1.0, band=1.1, verbose=True, fan=9.0):
    import bpy
    mcp, pip, dip, tm, tp = PRESETS[preset] if isinstance(preset, str) else preset
    mcp, pip, dip, tm, tp = [math.radians(a * scale) for a in (mcp, pip, dip, tm, tp)]

    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    wrist = np.array(arm.data.bones[f"{side}Hand"].head_local, float)
    mir = 1.0 if side == "Left" else -1.0

    gi = mesh.vertex_groups[f"{side}Hand"].index
    hand = [v.index for v in mesh.data.vertices
            if {g.group: g.weight for g in v.groups}.get(gi, 0) > 0.02]
    wgt = np.array([{g.group: g.weight for g in mesh.data.vertices[i].groups}.get(gi, 0.0) for i in hand])
    P = np.array([mesh.data.vertices[i].co for i in hand], float)
    rel = P - wrist
    rel[:, 0] *= mir                                   # 오른손은 왼손 공간으로 접는다

    s = rel @ F
    h = rel @ (-N)
    l = rel @ W
    # 손가락마다 길이가 달라(소지 17.2 ~ 중지 20.4) 관절 위치를 정점별로 맞춘다
    Lv = np.interp(l, [-4.32, -2.19, -0.11, 2.47], [17.2, 19.7, 20.4, 19.5])
    s0 = SPLIT[0] * Lv
    j1 = (SPLIT[1] - SPLIT[0]) * Lv
    j2 = (SPLIT[2] - SPLIT[0]) * Lv
    s1, h1 = curl_points(s - s0, h, [mcp, pip, dip], [np.zeros_like(s0), j1, j2], band)
    s1 = s1 + s0
    # 손가락 부챗살(좌우 벌어짐)을 중지 쪽으로 모은다 — 정점의 횡위치에 비례하는 연속 회전
    if fan:
        ang = -math.radians(fan) * np.clip(l / 4.0, -1.2, 1.2) * smoothstep(s0 - band, s0 + band * 0.6, s)
        q2 = _rot2(np.stack([s1 - s0, l], 1), np.zeros((len(s), 2)), ang)
        s1 = q2[:, 0] + s0
        l = q2[:, 1]
    Pf = F[None] * s1[:, None] + (-N)[None] * h1[:, None] + W[None] * l[:, None]

    # ---- 엄지
    st = rel @ THUMB_DIR
    ht = rel @ (-N)
    et = np.cross(THUMB_DIR, N)
    et /= np.linalg.norm(et)
    lt = rel @ et
    perp = np.sqrt(((rel - THUMB_DIR[None] * st[:, None]) ** 2).sum(1))
    t0 = THUMB_SPLIT[0] * L_THUMB
    tj1 = (THUMB_SPLIT[1] - THUMB_SPLIT[0]) * L_THUMB
    ts, th = curl_points(st - t0, ht, [tm, tp], [np.zeros_like(st), np.full_like(st, tj1)], band)
    ts = ts + t0
    mask = (1 - smoothstep(1.05, 1.9, perp)) * smoothstep(t0 - 1.2, t0 + 0.6, st)
    mask = mask * (1.0 if TMASK else 0.0)
    Pt = THUMB_DIR[None] * ts[:, None] + (-N)[None] * th[:, None] + et[None] * lt[:, None]

    Pn = Pf * (1 - mask[:, None]) + Pt * mask[:, None]
    Pn[:, 0] *= mir                                 # 왼손 공간 → 원래 좌표
    Pn = Pn + wrist

    Pn = P + (Pn - P) * np.clip(wgt, 0, 1)[:, None]   # 손목 경계: 전완 가중치만큼만 변형
    moved = np.linalg.norm(Pn - P, axis=1)
    for k, vi in enumerate(hand):
        if moved[k] > 1e-5:
            mesh.data.vertices[vi].co = Pn[k]
    mesh.data.update()
    if verbose:
        print("HAND", side, preset, "verts", len(hand), "max_move_mm", round(float(moved.max()) * 10, 1),
              "moved>1mm", int((moved > 0.1).sum()))
    return hand


def close_holes(mesh, side="Left", region=23.0, verbose=True):
    """손끝 단면(열린 관)을 메운다 — 손을 말면 단면이 카메라를 향해 구멍이 보이기 때문."""
    import bmesh
    import bpy
    from mathutils import Vector
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    wrist = np.array(arm.data.bones[f"{side}Hand"].head_local, float)
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bnd = [e for e in bm.edges if e.is_boundary]
    # 경계 루프 묶기
    loops, seen = [], set()
    for e in bnd:
        if e in seen:
            continue
        stack = [e]
        seen.add(e)
        loop = []
        while stack:
            cur = stack.pop()
            loop.append(cur)
            for v in cur.verts:
                for ne in v.link_edges:
                    if ne.is_boundary and ne not in seen:
                        seen.add(ne)
                        stack.append(ne)
        loops.append(loop)
    filled = 0
    for loop in loops:
        vs = {v for e in loop for v in e.verts}
        cs = np.array([v.co for v in vs])
        if np.linalg.norm(cs.mean(0) - wrist) > region:
            continue
        if len(loop) < 3 or len(loop) > 250:
            continue
        try:
            bmesh.ops.holes_fill(bm, edges=loop, sides=len(loop))
            filled += 1
        except Exception:
            pass
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    if verbose:
        print("CLOSE_HOLES", side, "loops", len(loops), "filled", filled)


TIPS = {  # 왼손 기준 손끝 (cm)
    "1": (43.4, -6.9, 79.4), "2": (46.5, -6.3, 78.3), "3": (48.4, -6.1, 79.3),
    "4": (51.7, -5.6, 80.3), "t": (51.6, -9.9, 89.8),
}


def add_tip_caps(mesh, side="Left", radius=0.52, inset=0.14, verbose=True):
    """손끝 단면(열린 셸)을 작은 구로 덮는다 — 손을 말았을 때 관 속이 보이지 않게."""
    import bmesh
    from mathutils import Vector
    mir = 1.0 if side == "Left" else -1.0
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bm.verts.ensure_lookup_table()
    new_idx = []
    for tag, t in TIPS.items():
        p = np.array(t, float).copy()
        p[0] *= mir
        axis = (THUMB_DIR if tag == "t" else F).copy()
        axis[0] *= mir
        c = Vector(tuple(p - axis * inset))
        n_before = len(bm.verts)
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=radius, calc_uvs=False)
        bm.verts.ensure_lookup_table()
        for v in bm.verts[n_before:]:
            v.co = v.co + c
        new_idx += list(range(n_before, len(bm.verts)))
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    g = mesh.vertex_groups[f"{side}Hand"]
    g.add(new_idx, 1.0, "REPLACE")
    if verbose:
        print("TIPCAPS", side, "new verts", len(new_idx), "total", len(mesh.data.vertices))
    return new_idx
