"""lighting — 공용 스튜디오 조명 (좌우 대칭 · 월드 앰비언트). Blender 전용.

04번 v1 반려의 원인: `.blend` 기본 조명이 **한쪽(+x)에만 키 라이트**를 두고 월드 앰비언트가
0.0035(사실상 0)였다. 그래서 먼 쪽 원판 면이 자기 그림자·역광만 받아 **순검정**으로 죽었고,
같은 재질의 두 원판이 한쪽은 검정·한쪽은 흰색으로 보였다.

원칙
  ① 기구·몸이 x=0 대칭이므로 **조명도 x→−x 거울쌍**으로 세운다 → 좌우가 같은 복사량을 받는다.
     (비대칭 키 하나를 세게 올리는 것보다, 대칭 키 두 개로 같은 대비를 만드는 쪽이 안전하다)
  ② 월드 앰비언트를 올려 **어떤 방향도 순검정으로 떨어지지 않게** 한다(바닥·원판 안쪽 면).
  ③ 세기는 물체 크기(m) 기준 절대값으로 적는다 — 편마다 "조금 더 밝게" 같은 상대 조정을 하지 않는다.

사용
    import lighting as LT
    LT.apply(bpy.context.scene)                      # 기본 STUDIO
    LT.apply(bpy.context.scene, preset="soft")        # 더 부드러운 변형
    px = LT.plate_tone(img_path, discs)              # 좌우 원판 휘도 측정(공용 QC)
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- 프리셋
# loc 은 **월드 미터**. mirror=True 인 등은 x 부호를 뒤집은 쌍으로 함께 세운다.
STUDIO = dict(
    # 앰비언트(월드)를 높여 **어떤 면도 순검정으로 떨어지지 않게** 한다 — v1 은 0.0035 였다.
    ambient=dict(color=(0.160, 0.167, 0.180), strength=1.0),
    lights=[
        dict(name="key", type="AREA", mirror=True, energy=215.0, size=3.6,
             loc=(2.7, -2.9, 2.6), target=(0.0, 0.15, 0.55)),
        dict(name="rim", type="AREA", mirror=True, energy=150.0, size=3.0,
             loc=(1.4, 3.4, 2.1), target=(0.0, 0.10, 0.52)),
        dict(name="fill", type="AREA", mirror=False, energy=150.0, size=4.4,
             loc=(0.0, -4.2, 1.2), target=(0.0, 0.10, 0.45)),
        dict(name="top", type="AREA", mirror=False, energy=95.0, size=4.0,
             loc=(0.0, 0.25, 3.7), target=(0.0, 0.20, 0.45)),
    ],
    # 프리셋별로 기구 톤을 같이 적는다(플레이트만 따로 어둡게 하는 판단을 한 곳에)
    plate_rgb=(0.072, 0.074, 0.080),
)

PRESETS = dict(studio=STUDIO)


def preset_spec(name="studio"):
    return PRESETS[name]


# ---------------------------------------------------------------- Blender 적용
def apply(scene=None, preset="studio", spec=None, keep_existing=False, verbose=True):
    """씬의 조명을 **대칭 스튜디오**로 교체하고 월드 앰비언트를 올린다.

    반환: 실제로 세운 조명 목록(이름·위치·에너지) — 매니페스트에 남겨 재현 가능하게 한다.
    """
    import bpy
    from mathutils import Vector

    sc = scene or bpy.context.scene
    sp = spec or preset_spec(preset)

    # 기존 조명 정리(비대칭 키가 남아 있으면 이 모듈의 보장이 깨진다)
    if not keep_existing:
        for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
            bpy.data.objects.remove(o, do_unlink=True)

    placed = []
    for L in sp["lights"]:
        locs = [tuple(L["loc"])]
        if L.get("mirror"):
            locs.append((-L["loc"][0], L["loc"][1], L["loc"][2]))
        for i, loc in enumerate(locs):
            nm = L["name"] if i == 0 else f"{L['name']}_m"
            ld = bpy.data.lights.new(nm, L["type"])
            ld.energy = float(L["energy"])
            if hasattr(ld, "shape"):
                ld.shape = "SQUARE"
            ld.size = float(L["size"])
            ob = bpy.data.objects.new(nm, ld)
            bpy.context.collection.objects.link(ob)
            ob.location = loc
            tgt = Vector(tuple(L["target"]))
            ob.rotation_euler = (tgt - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            placed.append(dict(name=nm, energy=float(L["energy"]), loc=[round(v, 3) for v in loc]))

    # 월드 앰비언트
    amb = sp["ambient"]
    w = sc.world or bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        col = tuple(amb["color"]) + (1.0,)
        bg.inputs["Color"].default_value = col
        bg.inputs["Strength"].default_value = float(amb["strength"])

    if verbose:
        print("LIGHTING", preset, "ambient", amb["color"], "x", amb["strength"],
              "| lights", len(placed))
    return dict(preset=preset, ambient=dict(amb), lights=placed)


# ---------------------------------------------------------------- 좌우 균일 QC
def discs_from_bar(bar, x_margin_m=None):
    """바 → 좌우 원판의 (중심, 반지름, 법선축) 목록. 렌더 카메라로 사영해 픽셀 휘도를 잰다."""
    a = bar.axis()
    out = []
    for side, stack in bar.sleeve_positions().items():
        for pl in stack:
            r = pl["dia_mm"] / 2000.0
            out.append(dict(side=side, mass_kg=pl["mass_kg"], r_m=r,
                            center=[a["point"][0] + pl["x_center"], a["point"][1], a["point"][2]],
                            axis=[1.0, 0.0, 0.0]))
    return out


def project_ortho(cam, pts, res):
    """ORTHO 카메라(ortho, yaw, pitch, target) → 픽셀 좌표. render04 의 CAM 기록과 같은 규약."""
    W, H = res
    scale = cam["ortho"]
    ppu = max(W, H) / scale                      # 픽셀/미터
    a, p = math.radians(cam["yaw"]), math.radians(cam["pitch"])
    fwd = (-math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p))
    right = (math.sin(a), math.cos(a), 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1],
          right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    c = cam["target"]
    out = []
    for P in pts:
        d = [P[i] - c[i] for i in range(3)]
        u = sum(d[i] * right[i] for i in range(3))
        v = sum(d[i] * up[i] for i in range(3))
        out.append((W / 2.0 + u * ppu, H / 2.0 - v * ppu))
    return out, ppu


def project_discs(cam, res, discs):
    """원판 → 픽셀 (중심, 반지름). 순수 수학 — Blender 안에서도 돌고, PIL 없이도 돈다."""
    if cam.get("ortho_view"):
        return []
    pts, ppu = project_ortho(cam, [d["center"] for d in discs], res)
    out = []
    for d, (cx, cy) in zip(discs, pts):
        out.append(dict(side=d["side"], mass_kg=d["mass_kg"], cx=round(cx, 2), cy=round(cy, 2),
                        r_px=round(d["r_m"] * ppu, 2)))
    return out


def plate_tone(img_path, discs_px, inner=0.30, outer=0.82):
    """원판 안쪽 고리 영역의 휘도 분포 — 좌우 평균 차이를 돌려준다.

    discs_px: `project_discs` 결과(cx·cy·r_px). 허브(강철)를 피하려고 중심 30%는 빼고,
    가장자리 안티에일리어싱을 피해 82% 까지만 쓴다.
    """
    from PIL import Image
    import numpy as np

    A = np.asarray(Image.open(img_path).convert("L"), float)
    H, W = A.shape[:2]
    per = {}
    for d in discs_px:
        cx, cy, r_px = d["cx"], d["cy"], d["r_px"]
        y0, y1 = int(max(0, cy - r_px)), int(min(H, cy + r_px + 1))
        x0, x1 = int(max(0, cx - r_px)), int(min(W, cx + r_px + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot((xx + 0.5) - cx, (yy + 0.5) - cy) / max(r_px, 1e-6)
        m = (rr >= inner) & (rr <= outer)
        vals = A[y0:y1, x0:x1][m]
        if vals.size < 40:
            per[d["side"]] = dict(n=int(vals.size), mean=None, median=None)
            continue
        per[d["side"]] = dict(n=int(vals.size), mean=round(float(vals.mean()), 2),
                              median=round(float(np.median(vals)), 2),
                              p10=round(float(np.percentile(vals, 10)), 2),
                              p90=round(float(np.percentile(vals, 90)), 2))
    L, R = per.get("Left", {}), per.get("Right", {})
    dm = None if (L.get("mean") is None or R.get("mean") is None) else round(abs(L["mean"] - R["mean"]), 2)
    dd = None if (L.get("median") is None or R.get("median") is None) else round(abs(L["median"] - R["median"]), 2)
    lo = min([v for v in (L.get("mean"), R.get("mean")) if v is not None] or [None])
    return dict(per_side=per, delta_mean=dm, delta_median=dd, dark_min=lo,
                ok=bool(dm is not None and dm <= 6.0 and dd is not None and dd <= 6.0))
