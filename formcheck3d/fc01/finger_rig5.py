"""finger_rig5 — `human-muscles` GLB 공용 리그에 **정식 손가락 관절 리그**(본 + 웨이트)를 심는다.

배경(왜 hand_deform 이 실패했나)
  hand_deform 은 정점을 손가락 축에 대한 2D 평면(F·N)에 눌러 놓고 그 평면 위에서 '종이 말듯'
  회전시켰다. 손가락은 원통인데 평면으로 접히니 손가락이 판처럼 납작해지고, 엄지의 회전축이
  손바닥 법선과 어긋나 있어 엄지가 뾰족하게 튀어나왔다.

이 모듈은 대신
  1) 손 메시에서 손가락별 **중심선(중앙값 u·w·n)** 과 MCP/PIP/DIP 관절 위치를 실측해
  2) Blender **본 3개(근위·중위·원위 지골) × 4지 + 엄지 3본(중수골·근위·원위)** 을 만들고
  3) 정점을 '손가락 관절 폴리라인의 캡슐 거리'로 분류해 마디 경계에서 부드럽게 섞는 웨이트를 준다.
     (손목 경계는 기존 ForeArm 가중치를 보존한 채 Hand 가중치만 나눠 갖는다)

사용
    import finger_rig5 as F5
    F5.build(arm, mesh, "Left"); F5.build(arm, mesh, "Right")
    F5.stash(arm)                 # 리그 데이터를 armature 커스텀 프로퍼티에 저장(포즈 솔버가 읽는다)

포즈는 pose_v4.solve(spec["fingers"] = "relaxed_open" | "light_fist" | "bar_grip") 로 들어간다.
"""
from __future__ import annotations

import json
import math

import numpy as np

# ---------------------------------------------------------------- 실측 상수(probe: pr_finger_geo / pr_finger_map)
# 손 프레임은 손 메시에서 다시 계산한다(좌우 대칭 보장). 여기 값은 검증용 기준.
FINGER_ORDER = ["pinky", "ring", "middle", "index"]
# 손가락별 횡중심 w (좌손 기준 실측: 손끝 25% 클러스터 / W + = 엄지 쪽)
WC_ABS = {"pinky": -4.30, "ring": -2.24, "middle": 0.00, "index": 2.38}
# MCP(웹라인) — 손가락 튜브가 손바닥에서 분리되는 u
U_MCP = 12.15
# 지골 길이 비 (MCP→끝 기준): 근위 45% · 중위 30% · 원위 25%
PHALANX = (0.45, 0.75)          # PIP, DIP 위치(정규화)
# 엄지: CMC→끝 기준 중수골 0.40 · 근위 0.72
THUMB_SPLIT = (0.40, 0.72)
# 웨이트 블렌드 반폭(cm)
BW_MCP = (0.35, 0.95)           # (시작, 폭) — 손목/손바닥 → 근위지골
BW_PIP = 0.42
BW_DIP = 0.32
R_TUBE = 1.95                   # 손가락 캡슐 반경(cm) — 굽힘힘줄·피부가 본 축에서 1.2~1.6cm 떨어져 있다
TIP_EXT = 2.2                   # 손끝 피부까지 닿는 원위 연장 길이(cm)

# 프리셋: (MCP, PIP, DIP, 엄지CMC, 엄지MCP, 엄지IP, 손가락 모음°, 엄지벌림°)
PRESETS = {
    "relaxed_open": dict(mcp=9.0, pip=13.0, dip=6.0, t_cmc=4.0, t_mcp=10.0, t_ip=12.0, fan=1.6, tabd=3.0),
    "light_fist":   dict(mcp=30.0, pip=42.0, dip=16.0, t_cmc=8.0, t_mcp=22.0, t_ip=26.0, fan=3.0, tabd=6.0),
    "bar_grip":     dict(mcp=42.0, pip=56.0, dip=12.0, t_cmc=10.0, t_mcp=30.0, t_ip=34.0, fan=4.0, tabd=8.0),
    # press_grip — 바를 **받치는** 그립(벤치·프레스·푸시업). 네 손가락 굽힘은 bar_grip 과 같고,
    # **엄지만 바 쪽으로 모아**(tabd 26 · cmc/mcp/ip 10/30/32) 바를 감싼다.
    # 04 메시 실측: 엄지가 바에서 45 mm 떨어져 옆으로 튀어나와 있었다 → tabd 0/15/30/45/70 스윕에서
    # 탭 30 이 좌 15.7 / 우 11.9 mm(바 14.0) 로 가장 "감싸고 뚫지 않는" 값이라 26 으로 잡았다.
    "press_grip":   dict(mcp=42.0, pip=56.0, dip=12.0, t_cmc=14.0, t_mcp=40.0, t_ip=45.0, fan=4.0, tabd=40.0),
    # 바닥 접지(플랭크·푸시업) — 손이 기구가 아니라 **매트**에 놓인다.
    #   floor_flat : 손바닥을 펴서 바닥에. 손가락은 거의 펴되 **모아서**(fan 8) 붙이고 살짝만 굽힌다.
    #                rest 손은 손가락이 부챗살처럼 벌어져 있어 "거미손"이 된다 — fan 이 그걸 닫는다.
    #   floor_fist : 주먹 접지(손목 중립). 손가락을 감아 손바닥에 붙이고 엄지는 검지 옆에 둔다.
    #   실측 튜닝(06 플랭크): 손바닥 살(두꺼운 어금니 근육)이 매트에 닿을 때 네 손가락 끝이
    #   ±5 mm 안에 오도록 — 손가락별 굽힘은 `finger_scale`(grip.GROUND_MODES)로 준다.
    "floor_flat":   dict(mcp=10.0, pip=14.0, dip=6.0, t_cmc=-20.0, t_mcp=-14.0, t_ip=-10.0,
                         fan=8.0, tabd=5.0),
    # 바닥 접지 + **엄지까지 매트에 눕힌** 손(푸시업·벤치 대신 바닥을 미는 자세).
    #   floor_flat 의 엄지(t_cmc −20·t_mcp −14·t_ip −10)는 이 리그에서 엄지를 **위로 쳐들어**
    #   손바닥이 눕는데도 엄지만 30~40 mm 떠 있었다(11번 사용자 지적: "엄지손가락이 위로 쳐들려있는").
    #   손목 관절(44 mm)에서 엄지 CMC 가 시작하므로, 지절을 펴서(–6/–9/–4) 관절이
    #   43 → 27 → 18 → 13 mm 로 내려앉아 지절 살이 매트에 닿고, tabd 10 으로 검지와 벌어진다.
    #   (메시 실측 2026-12-03: 엄지 끝 살 3.9 mm 접지 · 손가락 5~9 mm — 나머지 네 손가락과 같은 높이)
    "floor_flat_push": dict(mcp=10.0, pip=14.0, dip=6.0, t_cmc=-6.0, t_mcp=-9.0, t_ip=-4.0,
                            fan=8.0, tabd=10.0),
    "floor_fist":   dict(mcp=54.0, pip=74.0, dip=22.0, t_cmc=12.0, t_mcp=34.0, t_ip=30.0, fan=6.0, tabd=14.0),
}


def nz(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _med(a):
    return float(np.median(a)) if len(a) else 0.0


def _side_groups(mesh, side):
    """그 손에 속한 버텍스 그룹(손 + 손가락 본) 인덱스 집합."""
    pre = "L" if side == "Left" else "R"
    keep = {f"{side}Hand"} | {f"{pre}_{n}_{k}" for n in FINGER_ORDER for k in (1, 2, 3)} | \
           {f"{pre}_thumb_{n}" for n in ("meta", "prox", "dist")}
    return {g.index for g in mesh.vertex_groups if g.name in keep}, keep


def hand_verts(mesh, side):
    """손 영역 정점(재빌드에도 안정적이다 — 손/손가락 가중치 어느 쪽이든 0.02 초과)."""
    idxs, _ = _side_groups(mesh, side)
    out = []
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group in idxs and g.weight > 0.02:
                out.append(v.index)
                break
    return out


# ---------------------------------------------------------------- 손 프레임
def hand_frame(arm, mesh, side):
    """F(손목→손끝) · N(손등 법선) · W(F×N, 좌손 + = 엄지 쪽)."""
    hand = hand_verts(mesh, side)
    P = np.array([mesh.data.vertices[i].co for i in hand], float)
    wrist = np.array(arm.data.bones[f"{side}Hand"].head_local, float)
    rel = P - wrist
    d = np.linalg.norm(rel, axis=1)
    F = nz(P[d > 0.90 * d.max()].mean(0) - wrist)
    Q = rel - rel.mean(0)
    _ev, evecs = np.linalg.eigh(Q.T @ Q)
    N = evecs[:, 0]
    if abs(N @ F) > 0.5:
        N = evecs[:, 1]
    if N @ np.array([0.0, 1.0, 0.0]) < 0:
        N = -N
    N = nz(N - F * (N @ F))
    W = nz(np.cross(F, N))
    return dict(wrist=wrist, F=F, N=N, W=W, verts=hand, P=P)


def _world(fr, u, w, n):
    return fr["wrist"] + fr["F"] * u + fr["W"] * w + fr["N"] * n


def _to_uw(fr, P):
    rel = P - fr["wrist"]
    return rel @ fr["F"], rel @ fr["W"], rel @ fr["N"]


# ---------------------------------------------------------------- 분석
def _refine_chain(P, pts, lens, radius=1.15, iters=3, verbose=False):
    """관절 체인을 실제 튜브 중심선에 맞춰 **재중심화**한다.

    초기 체인은 손끝/기저 단일 정점에서 유도되므로 엄지처럼 축이 기울면 한쪽으로
    치우친다(→ 굽힐 때 손끝이 뾰족하게 튀는 원인). 체인 둘레 정점의 구간별 무게중심으로
    관절 위치를 반복 보정하면 체인이 튜브 한가운데에 놓인다.
    """
    pts = np.array(pts, float).copy()
    lens = np.array(lens, float)
    total = float(lens.sum())
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    for _ in range(iters):
        dmin = np.full(len(P), 1e9)
        ell = np.zeros(len(P))
        for k in range(3):
            a, b = pts[k], pts[k + 1]
            dist, t = _seg_dist(P, a, b)
            upd = dist < dmin
            dmin[upd] = dist[upd]
            ell[upd] = cum[k] + t[upd] * lens[k]
        m = dmin < radius
        if int(m.sum()) < 40:
            break
        new = [pts[0].copy()]
        for k in range(1, 4):
            g = cum[k]
            win = max(0.35, total * 0.05)
            q = m & (np.abs(ell - g) < win)
            new.append(P[q].mean(0) if int(q.sum()) >= 12 else pts[k])
        new = np.array(new)
        # 최소길이 보존(과보정 방지)
        new[0] = pts[0] if float(np.linalg.norm(new[1] - new[0])) < 0.4 else new[0]
        pts = new
        lens = np.array([float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(3)])
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        total = float(lens.sum())
    return pts, lens


def analyse(arm, mesh, side):
    """손가락 5개의 관절 체인을 실측한다. 반환 단위 = cm(메시 좌표계).

    오른손은 왼손 실측을 **손목 기준으로 대칭 복사**한다 — 메시 근육 아일랜드의 좌우 비대칭
    때문에 따로 재면 엄지축이 틀어져 양손이 서로 다르게 굽는다.
    """
    if side == "Right":
        L = analyse(arm, mesh, "Left")
        fr = hand_frame(arm, mesh, "Right")
        Fl, Wl, Nl, wl = L["F"], L["W"], L["N"], L["wrist"]
        M = np.array([1.0, 1.0, 1.0])

        def conv(pts):
            """왼손 프레임 좌표(u,w,n) → 오른손 세계 좌표(w 부호 반전)."""
            d = np.atleast_2d(pts) - wl
            uu, ww, nn = d @ Fl, d @ Wl, d @ Nl
            return fr["wrist"] + uu[:, None] * fr["F"] + (-ww)[:, None] * fr["W"] + nn[:, None] * fr["N"]

        out = dict(side="Right", wrist=fr["wrist"], F=fr["F"], N=fr["N"], W=fr["W"],
                   verts=None, fingers=[], thumb=None)
        for ch in L["fingers"] + [L["thumb"]]:
            j = conv(ch["joints"])
            ax = nz(j[-1] - j[0])
            rec = dict(name=ch["name"], side="Right", joints=j, axis=ax, lens=list(ch["lens"]),
                       e=nz(np.cross(ax, -fr["N"])), wc=-ch["wc"])
            if ch["name"] == "thumb":
                out["thumb"] = rec
            else:
                out["fingers"].append(rec)
        return out

    sg = 1.0 if side == "Left" else -1.0
    fr = hand_frame(arm, mesh, side)
    P, hand = fr["P"], fr["verts"]
    u, w, n = _to_uw(fr, P)
    d = np.linalg.norm(P - fr["wrist"], axis=1)
    fingers = []
    for name in FINGER_ORDER:
        wc = WC_ABS[name] * sg
        # 손끝: 그 손가락 밴드에서 가장 먼 정점
        band = (np.abs(w - wc) < 0.75) & (u > U_MCP + 2.0)
        if band.sum() < 10:
            band = (np.abs(w - wc) < 1.0) & (u > U_MCP)
        utip = float(np.percentile(u[band], 99.7))
        uj = [U_MCP, U_MCP + PHALANX[0] * (utip - U_MCP), U_MCP + PHALANX[1] * (utip - U_MCP), utip]
        pts = []
        for u0 in uj:
            q = (np.abs(u - u0) < 0.30) & (np.abs(w - wc) < 0.85)
            if q.sum() < 6:
                q = (np.abs(u - u0) < 0.55) & (np.abs(w - wc) < 1.00)
            ww = _med(w[q]) if q.sum() else wc
            nn = _med(n[q]) if q.sum() else 0.0
            pts.append(_world(fr, u0, ww, nn))
        pts = np.array(pts)
        pts, L2 = _refine_chain(P, pts, [float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(3)])
        a = nz(pts[-1] - pts[0])
        L = list(L2)
        fingers.append(dict(name=name, side=side, joints=pts, axis=a, lens=L,
                            e=nz(np.cross(a, -fr["N"])), wc=wc))
    # ---- 엄지
    tm = (w * sg > 3.2) & (u > 5.0)
    if tm.sum() < 50:
        tm = (w * sg > 2.6) & (u > 4.0)
    tp = P[tm]
    # 손끝: 가장 가쪽(w*sg 최대) 정점 근처
    wt = w[tm] * sg
    rough_tip = tp[int(np.argmax(wt))]
    ax0 = nz(rough_tip - fr["wrist"])
    t0 = (tp - fr["wrist"]) @ ax0
    cut = np.percentile(t0, 99.4)
    far = tp[t0 >= cut - 0.30]
    tip = far.mean(0) if len(far) >= 6 else rough_tip
    # CMC(중수골 기저): 손목에서 가장 가까운 엄지영역 정점
    d2 = np.linalg.norm(tp - fr["wrist"], axis=1)
    base = tp[int(np.argmin(d2))]
    axis = nz(tip - base)
    Lt = float(np.linalg.norm(tip - base))
    pts = [base]
    for f in THUMB_SPLIT:
        want = base + axis * (Lt * f)
        # 그 지점 근처 정점들의 무게중심으로 보정
        dd = np.linalg.norm(tp - want, axis=1)
        q = dd < 0.9
        pts.append(tp[q].mean(0) if q.sum() >= 6 else want)
    pts.append(tip)
    pts = np.array(pts)
    d0 = [float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(3)]
    pts, Lt2 = _refine_chain(P, pts, d0, radius=1.3, iters=4)
    # 축·길이 재계산(보정점 기준)
    segs = [(pts[k + 1] - pts[k]) for k in range(3)]
    L = list(Lt2)
    thumb = dict(name="thumb", side=side, joints=pts, axis=nz(pts[-1] - pts[0]), lens=L,
                 e=nz(np.cross(nz(pts[-1] - pts[0]), -fr["N"])), wc=float(w[tm].mean()))
    return dict(side=side, wrist=fr["wrist"], F=fr["F"], N=fr["N"], W=fr["W"],
                fingers=fingers, thumb=thumb, verts=hand)


def _bone_names(side, name):
    pre = "L" if side == "Left" else "R"
    if name == "thumb":
        return [f"{pre}_thumb_meta", f"{pre}_thumb_prox", f"{pre}_thumb_dist"]
    return [f"{pre}_{name}_1", f"{pre}_{name}_2", f"{pre}_{name}_3"]


# ---------------------------------------------------------------- 본 생성
def fill_finger_holes(arm, mesh, side, info, radius=3.0, verbose=True):
    """손가락 안쪽 근육·힘줄 튜브의 **열린 단면을 막는다**.

    이 모델은 해부 모델이라 근육/힘줄이 잘린 빈 튜브(열린 섬)로 되어 있다. 손가락을 굽히면
    맞닿아 있던 단면이 벌어져 속이 보이고 톱니 같은 구멍이 생긴다. 단면을 n-gon 으로 메우면
    굽힌 자세에서도 피부처럼 닫힌다. (정점 위치는 바꾸지 않는다)
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    pts = np.concatenate([np.array(ch["joints"]) for ch in info["fingers"] + [info["thumb"]]])
    bnd = [e for e in bm.edges if e.is_boundary]
    seen = set()
    loops = []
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
        if len(loop) < 3 or len(loop) > 500:
            continue
        vs = {v for e in loop for v in e.verts}
        c = np.array([v.co for v in vs]).mean(0)
        if float(np.min(np.linalg.norm(pts - c, axis=1))) > radius:
            continue
        try:
            r = bmesh.ops.contextual_create(bm, geom=loop)
            faces = r.get("faces", [])
            if not faces:
                r2 = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=loop)
                faces = [g for g in r2.get("geom", []) if isinstance(g, bmesh.types.BMFace)]
            for f in faces:
                f.smooth = True
            filled += len(faces)
        except Exception:
            pass
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    if verbose:
        print("FILL_HOLES", side, "loops", len(loops), "faces", filled)


def build(arm, mesh, side, verbose=True, fill_holes=False, cap_tips=False):
    import bpy
    from mathutils import Vector

    info = analyse(arm, mesh, side)
    chains = info["fingers"] + [info["thumb"]]
    bpy.context.view_layer.objects.active = arm
    prev_mode = arm.mode
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    made = []
    for ch in chains:
        names = _bone_names(side, ch["name"])
        pts = ch["joints"]
        for k, nm in enumerate(names):
            if nm in eb:
                b = eb[nm]
            else:
                b = eb.new(nm)
                b.use_deform = True
                made.append(nm)
            b.head = Vector(tuple(pts[k]))
            b.tail = Vector(tuple(pts[k + 1]))
            b.parent = eb[f"{side}Hand"] if k == 0 else eb[names[k - 1]]
            b.use_connect = k > 0
        # 롤: 손가락 굽힘축(e)이 본 로컬 X 가 되도록 — 디버그/수작업 편의
        for k, nm in enumerate(names):
            b = eb[nm]
            b.align_roll(Vector(tuple(ch["e"])))
    bpy.ops.object.mode_set(mode=prev_mode if prev_mode != "EDIT" else "OBJECT")

    # ------------------------------------------------------------- 웨이트
    if fill_holes:
        fill_finger_holes(arm, mesh, side, info, verbose=verbose)
    if cap_tips:
        cap_fingertips(mesh, side, info, verbose=verbose)
    _weights(arm, mesh, side, info, verbose=verbose)
    set_preserve_volume(mesh, True)
    return info


def _seg_dist(P, a, b):
    """점들 P 에서 선분 ab 까지의 거리와, 선분 위 파라미터(0..1)."""
    ab = b - a
    L2 = float(ab @ ab) + 1e-12
    t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
    proj = a[None] + t[:, None] * ab[None]
    return np.linalg.norm(P - proj, axis=1), t


def _weights(arm, mesh, side, info, verbose=True, smooth_iters=9, smooth_lambda=0.6):
    """캡슐 거리 웨이트 → **메시 위상 스무딩** → 그룹 기록.

    위상 스무딩이 핵심이다: 근육 모델은 힘줄·근막 판(sheet)이 여러 마디에 걸쳐 이어져 있어
    웨이트가 인접 정점에서 급격히 갈리면 판이 날카로운 날(blade)로 늘어난다. 정점당 웨이트를
    이웃 정점 평균으로 몇 회 완화하면 판이 피부처럼 연속적으로 휘어진다.
    """
    me = mesh.data
    side_idx, _ = _side_groups(mesh, side)
    hand = hand_verts(mesh, side)
    n = len(hand)
    hidx = {vi: j for j, vi in enumerate(hand)}
    P = np.array([me.vertices[i].co for i in hand], float)
    # 재빌드 안전: 손+손가락 가중치 합을 '손 가중치'로 본다
    wH = np.array([sum(g.weight for g in me.vertices[i].groups if g.group in side_idx) for i in hand], float)
    wH = np.clip(wH, 0.0, 1.0)

    chains = info["fingers"] + [info["thumb"]]
    cols, names = [], {}
    for ch in chains:
        nm = _bone_names(side, ch["name"])
        names[ch["name"]] = nm
        cols += nm
    C = len(cols) + 1                     # 0 = Hand
    Wt = np.zeros((n, C))

    # ---- 손가락별 캡슐 거리 → **거리 기반 연속 혼합**(보로노이 경계에서 생기는 단절 제거)
    K = len(chains)
    dK = np.full((K, n), 1e9)
    eK = np.zeros((K, n))
    for ci, ch in enumerate(chains):
        pts, lens = ch["joints"], ch["lens"]
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        # 끝단 연장: 손끝 피부는 본 끝(tail)보다 1.5cm 더 나가 있다. 연장 구간을 넣어야
        # 손끝 정점이 Hand 에 남아 뾰족하게 늘어나지 않고 원위지골에 단단히 붙는다.
        tip_dir = nz(pts[3] - pts[2])
        segs = [(pts[k], pts[k + 1], cum[k], lens[k]) for k in range(3)]
        segs.append((pts[3], pts[3] + tip_dir * TIP_EXT, cum[3], TIP_EXT))
        for a, b, c0, ln in segs:
            dist, t = _seg_dist(P, a, b)
            ell = c0 + t * ln
            upd = dist < dK[ci]
            dK[ci, upd] = dist[upd]
            eK[ci, upd] = ell[upd]

    rk = 1.0 - smoothstep(R_TUBE * 0.55, R_TUBE, dK)
    tot = rk.sum(0)
    rk = rk / np.maximum(1.0, tot)[None, :]

    for ch in chains:
        for nm in names[ch["name"]]:
            if nm not in mesh.vertex_groups:
                mesh.vertex_groups.new(name=nm)

    Wt[:, 0] = 1.0
    for ci, ch in enumerate(chains):
        lens = ch["lens"]
        L1, L2 = lens[0], lens[0] + lens[1]
        ell = eK[ci]
        hb = 1.0 - smoothstep(BW_MCP[0], BW_MCP[0] + BW_MCP[1], ell)
        b2 = smoothstep(L1 - BW_PIP, L1 + BW_PIP, ell)
        b3 = smoothstep(L2 - BW_DIP, L2 + BW_DIP, ell)
        rest = rk[ci] * (1.0 - hb)
        base = 1 + 3 * ci
        Wt[:, base] = rest * (1 - b2)
        Wt[:, base + 1] = rest * b2 * (1 - b3)
        Wt[:, base + 2] = rest * b2 * b3
        Wt[:, 0] -= rest
    Wt[:, 0] = np.clip(Wt[:, 0], 0.0, 1.0)

    # ---- 공간(복셀) 스무딩 — 근육 모델은 서로 겹힌 섬(island)으로 이루어져 있어
    #      위상 스무딩만으로는 섬마다 값이 갈려 관절에서 가는 틈(seam)이 생긴다.
    VOX = 0.30
    keys = [tuple(np.floor(P[j] / VOX).astype(int)) for j in range(n)]
    uniq = {}
    for j, k in enumerate(keys):
        uniq.setdefault(k, []).append(j)
    grid = {k: Wt[v].mean(0) for k, v in uniq.items()}
    NB6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for _ in range(smooth_iters):
        new = {}
        for k, w in grid.items():
            acc = w.copy()
            cnt = 1.0
            for d in NB6:
                nbk = (k[0] + d[0], k[1] + d[1], k[2] + d[2])
                if nbk in grid:
                    acc += smooth_lambda * grid[nbk]
                    cnt += smooth_lambda
            new[k] = acc / cnt
        grid = new
    for j, k in enumerate(keys):
        Wt[j] = 0.35 * Wt[j] + 0.65 * grid[k]
    s = Wt.sum(1)
    s[s < 1e-9] = 1.0
    Wt /= s[:, None]
    Wt *= wH[:, None]

    # ---- 기록 (가중치를 0.005 단위로 묶어 호출 수를 줄임)
    ghand = mesh.vertex_groups[f"{side}Hand"]
    ghand.add(hand, 0.0, "REPLACE")
    for c in range(C):
        w = Wt[:, c]
        sel = np.where(w > 1e-4)[0]
        if not len(sel):
            continue
        g = ghand if c == 0 else mesh.vertex_groups[cols[c - 1]]
        q = np.round(w[sel] / 0.005).astype(int)
        for val in np.unique(q):
            idxs = [hand[j] for j in sel[q == val]]
            g.add(idxs, float(val * 0.005), "REPLACE")
    # 손가락 그룹 중 비어 있는 정점 정리
    me.update()
    if verbose:
        per = {nm: int((Wt[:, 1 + i] > 0.05).sum()) for i, nm in enumerate(cols)}
        print("FINGER_RIG", side, "bones", len(cols), "hand verts", n, "per-bone>5%", per)


# ---------------------------------------------------------------- 리그 데이터 저장
def stash(arm, infos):
    """포즈 솔버(pose_v4)가 읽을 손가락 리그 데이터를 armature 커스텀 프로퍼티에 저장."""
    out = {}
    for side, info in infos.items():
        d = dict(N=[float(x) for x in info["N"]], F=[float(x) for x in info["F"]],
                 W=[float(x) for x in info["W"]], fingers=[], thumb=None)
        for ch in info["fingers"] + [info["thumb"]]:
            rec = dict(name=ch["name"], bones=_bone_names(side, ch["name"]),
                       e=[float(x) for x in ch["e"]], lens=[float(x) for x in ch["lens"]],
                       joints=[[float(x) for x in p] for p in ch["joints"]])
            if ch["name"] == "thumb":
                d["thumb"] = rec
            else:
                rec["wc"] = float(ch["wc"])
                d["fingers"].append(rec)
        out[side] = d
    arm["finger_rig"] = json.dumps(out)
    return out


def load(arm):
    return json.loads(arm.get("finger_rig", "{}"))


# ---------------------------------------------------------------- 포즈
def _rq(deg, axis):
    a = nz(axis)
    h = math.radians(deg) / 2.0
    return np.array([a[0] * math.sin(h), a[1] * math.sin(h), a[2] * math.sin(h), math.cos(h)])


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def pose_D(hand_D, rig_data, preset="relaxed_open", scale=1.0, side="Left"):
    """손가락 본 D(armature-space rest→posed 회전) 를 만든다.

    hand_D: pose_v4 가 푼 {side}Hand 의 D 쿼터니언. 손가락은 손의 자식이므로
            D = hand_D · R(굽힘축, 누적각) 로 준다(누적각 = 그 마디까지의 절대 굽힘).
    scale: 수(전 손가락 공통) 또는 **손가락별 dict**{"index":0.9, "pinky":0.6, "thumb":0.8}.
            손가락 길이가 달라(중지 83 mm · 소지 57 mm) 한 값으로 굽히면 짧은 손가락이
            바를 파고든다 — 바 지름에 맞춰 변마다 굽힘을 정할 때 dict 로 넘긴다(`grip.fit_fingers`).
    """
    p = PRESETS[preset] if isinstance(preset, str) else preset
    sg = 1.0 if side == "Left" else -1.0
    N = np.array(rig_data["N"], float)
    D = {}
    for fr in rig_data["fingers"]:
        sf = float(scale.get(fr["name"], 1.0)) if isinstance(scale, dict) else float(scale)
        e = np.array(fr["e"], float)
        cum = [p["mcp"] * sf, (p["mcp"] + p["pip"]) * sf,
               (p["mcp"] + p["pip"] + p["dip"]) * sf]
        # 검지~소지 모음(중지 쪽으로 살짝) — wc 부호로 방향을 정한다
        fan = p.get("fan", 0.0) * sf * float(np.clip(-fr["wc"] * sg / 4.3, -1, 1))
        for k, nm in enumerate(fr["bones"]):
            share = fan if k == 0 else fan * 0.35
            D[nm] = _qmul(hand_D, _qmul(_rq(share, N), _rq(cum[k], e)))
    th = rig_data["thumb"]
    st_ = float(scale.get("thumb", 1.0)) if isinstance(scale, dict) else float(scale)
    e = np.array(th["e"], float)
    cum = [p["t_cmc"] * st_, (p["t_cmc"] + p["t_mcp"]) * st_,
           (p["t_cmc"] + p["t_mcp"] + p["t_ip"]) * st_]
    abd = p.get("tabd", 0.0) * st_ * sg
    for k, nm in enumerate(th["bones"]):
        D[nm] = _qmul(hand_D, _qmul(_rq(abd if k < 2 else abd * 0.5, N), _rq(cum[k], e)))
    return D


def bone_names(side):
    out = []
    for name in FINGER_ORDER + ["thumb"]:
        out += _bone_names(side, name)
    return out


def extra_bones(arm):
    """pose_bl.Rig(arm, extra=...) 에 넘길 (bone, parent) 목록."""
    out = []
    for side, info in load(arm).items():
        for fr in info["fingers"] + ([info["thumb"]] if info.get("thumb") else []):
            names = fr["bones"]
            for k, nm in enumerate(names):
                out.append((nm, f"{side}Hand" if k == 0 else names[k - 1]))
    return out


def cap_fingertips(mesh, side, info, verbose=True):
    """손끝의 열린 단면(관)을 중심점 팬으로 막고 그 정점을 **말단지골**에 100% 묶는다.

    열린 관을 그대로 두면 손가락을 굽혔을 때 손끝이 검은 점처럼 보인다.
    """
    import bmesh
    from mathutils import Vector
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    tips = []
    for ch in info["fingers"] + [info["thumb"]]:
        tips.append((np.array(ch["joints"][3]), ch["lens"] and _bone_names(side, ch["name"])[-1]))
    bnd = [e for e in bm.edges if e.is_boundary]
    seen = set()
    loops = []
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
    made = []
    capped = 0
    for loop in loops:
        if len(loop) < 4 or len(loop) > 200:
            continue
        vs = {v for e in loop for v in e.verts}
        c = np.array([v.co for v in vs]).mean(0)
        best = min(tips, key=lambda t: float(np.linalg.norm(t[0] - c)))
        if float(np.linalg.norm(best[0] - c)) > 0.9:
            continue
        cv = bm.verts.new(Vector(tuple(c)))
        order = list(vs)
        # 각도 정렬
        nrm = np.array([0.0, 0.0, 0.0])
        for f in {f for e in loop for f in e.link_faces}:
            nrm = nrm + np.array(f.normal)
        nrm = nrm / (np.linalg.norm(nrm) + 1e-9)
        e1 = np.cross(nrm, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 1e-4:
            e1 = np.cross(nrm, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        order.sort(key=lambda v: np.arctan2(float((np.array(v.co) - c) @ e2), float((np.array(v.co) - c) @ e1)))
        for i in range(len(order)):
            a, b = order[i], order[(i + 1) % len(order)]
            try:
                f = bm.faces.new((a, b, cv))
                f.smooth = True
            except Exception:
                pass
        capped += 1
        made.append((best[1], cv))
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.verts.index_update()
    new_idx = [(bn, cv.index) for bn, cv in made if cv.is_valid]
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    for bn, vi in new_idx:
        g = mesh.vertex_groups.get(bn)
        if g:
            g.add([vi], 1.0, "REPLACE")
    if verbose:
        print("CAP_TIPS", side, "capped", capped, "verts", len(new_idx))


def set_preserve_volume(mesh, on=True):
    """Armature 모디파이어를 듀얼쿼터(부피 보존) 스키닝으로 — 큰 관절 굽힘에서 납작해짐을 줄인다."""
    for m in mesh.modifiers:
        if m.type == "ARMATURE":
            try:
                m.use_deform_preserve_volume = on
            except Exception:
                pass
