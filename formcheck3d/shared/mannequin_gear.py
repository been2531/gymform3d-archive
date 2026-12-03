"""mannequin_gear — `@formcheck.ink` 공용 마네킹 복장(확정 규격)과 전 종목 자동 적용 훅.

2026-12-02 사용자 확정 복장
  ① 민무늬 페이스(Blender Studio Planar 두부) ② 힙한 핏 차콜 숏 비니
  ③ 심리스 쿼드 차콜 컴프레션 쇼츠 + 허리밴드

## 왜 이 모듈이 따로 있는가

복장은 `fc01~07` 뿐 아니라 **앞으로 추가되는 모든 종목(fc08+)** 의 렌더에 똑같이 붙어야
한다. 그래서 포즈 스크립트마다 복장 코드를 복사하지 않고,

    import mannequin_gear as MG
    MG.ensure_gear(mesh_obj, arm_obj)      # 없으면 만들고, 구워져 있으면 그대로 쓴다
    MG.sync_gear_hl(mesh_obj)              # 몸의 hl(빨강/초록/호박)을 쇼츠로 투과

두 줄만 남긴다. 공용 원본 `shared/formcheck_rig.blend` 에는 복장이 **구워져** 있으므로
새 스크립트는 블렌드를 열기만 해도 민무늬 페이스·비니·쇼츠가 따라온다(`ensure_gear` 는
이미 있으면 아무것도 다시 만들지 않는다 — 멱등).

## hl(발광) 투과 규약

몸(`char1`)의 `hl` 컬러 속성은 **POINT/FLOAT_COLOR** 다(정점별). 쇼츠는 **CORNER/BYTE_COLOR**
(루프별)를 쓴다. 도메인이 다르므로 정점 인덱스로 루프 색을 읽으면 엉뚱한 면이 켜진다
(06B 정면에서 쇼츠 아래쪽에 얇은 초록 선으로 보이던 결함). `sync_shorts_hl` 은
  · 몸 색을 (도메인에 맞게) 정점 대표색으로 정규화하고
  · 쇼츠 정점 → 몸 표면 최근접(BVH 투영) 매핑을 거쳐
  · 루프 색으로 정확히 기록한다.
매핑·도메인 변환 코어는 bpy 없이 도는 순수 함수라 `pytest` 가 회귀를 잡는다.
"""
from __future__ import annotations

import json
import math
import os

try:                                    # Blender 밖(pytest)에서도 순수 함수는 import 가능해야 한다
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
    from mathutils import kdtree
    try:
        from mathutils.bvhtree import BVHTree
    except Exception:                   # pragma: no cover
        BVHTree = None
    _HAS_BPY = True
except Exception:                       # pragma: no cover
    bpy = bmesh = Vector = Matrix = kdtree = BVHTree = None
    _HAS_BPY = False


HBM_PATH = "/workspace/work/avsb/mq/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend"

# 구워진 공용 원본에서 찾을 이름들 (새 스크립트는 이 이름만 알면 된다)
GEAR_OBJECTS = ("faceless_head", "pro_shorts", "pro_beanie", "pro_beanie_label")
GEAR_TAG = "formcheck_gear"            # 오브젝트 커스텀 속성 — 톤/조명 자동 적용에서 제외

# 확정 규격 기본값 — 종목별로 바꾸지 않는다
PRESET = dict(
    cut_z=166.0,            # char1 두부 절단 높이(뒤통수) — 두부 껍데기 안으로 들어가는 높이
    face_cut_z=157.5,       # 앞얼굴(턱밑) 절단
    face_cut_y=-2.2,
    ear_shrink=0.07,        # 두부 껍데기와 겹치는 귀·관자 원본 두부 접어넣기
    taper_z=163.0,          # 절단선 목 테이퍼링 시작
    taper=0.90,
    waist_z=105.0,          # 쇼츠 허리선
    thigh_z=71.5,           # 쇼츠 밑단
    band_h=3.0,             # 허리밴드 높이
    beanie_hem_z=168.10,    # 비니 밑단
)

_HL_CHANNELS = ("r", "g", "b")

# ---------------------------------------------------------------- 두부 바디 재질
HEAD_MATERIAL = "clay_head"


def head_body_material(rebuild=False):
    """민무늬 두부 전용 바디 재질 `clay_head` — `clay` 복사본에서 **바디 노멀맵만 뺀다**.

    왜(2026-12-03): 두부는 HBM 의 'Head - Planar' 라 UV 가 몸통과 다르다. 몸통 근육
    노멀맵(`tex_0_rig_normal`)이 그대로 얹히면 목·턱에 줄무늬 음영이 생겨 몸통과
    이질감이 난다(실측: 같은 base/rough 인데 두부 중앙값이 흉부보다 11/255 어두웠다).
    base·roughness·specular 값은 `body_material.apply()` 가 `clay`·`clay_head` 를 같은
    값으로 칠하므로 두부와 몸통의 톤은 동일하다(발광 경로도 복사로 그대로 유지).
    """
    if not _HAS_BPY:
        return None
    src = bpy.data.materials.get("clay")
    mat = bpy.data.materials.get(HEAD_MATERIAL)
    if src is None:
        return mat
    if mat is not None and not rebuild:
        return mat
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = src.copy()
    mat.name = HEAD_MATERIAL
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and "Normal" in bsdf.inputs:
        for link in list(bsdf.inputs["Normal"].links):
            mat.node_tree.links.remove(link)
    for node in [n for n in mat.node_tree.nodes if n.type == "NORMAL_MAP"]:
        mat.node_tree.nodes.remove(node)
    return mat


def _assign_head_material(head_obj):
    """구워진 두부에도 `clay_head` 를 물린다(멱등)."""
    mat = head_body_material()
    if mat is None or head_obj is None:
        return None
    if head_obj.data.materials and head_obj.data.materials[0] is mat:
        return mat
    head_obj.data.materials.clear()
    head_obj.data.materials.append(mat)
    return mat


# ====================================================================== 순수 로직
def _clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(x, a, b):
    """a~b 사이에서 0→1 (a==b 이면 1)."""
    if a == b:
        return 1.0 if x >= b else 0.0
    t = _clamp01((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def point_colors_from_corner_colors(corner_colors, loop_vertex_indices, n_verts,
                                    weights=None):
    """CORNER(루프) 색 → 정점 대표색(평균). `weights` 로 루프 가중(면적 등)을 줄 수 있다.

    몸 색이 CORNER 도메인인 블렌드에서도 쇼츠 매핑이 성립하도록 도메인을 흡수한다.
    """
    acc = [[0.0, 0.0, 0.0, 0.0] for _ in range(n_verts)]
    cnt = [0.0] * n_verts
    for i, vi in enumerate(loop_vertex_indices):
        w = 1.0 if weights is None else float(weights[i])
        c = corner_colors[i]
        a = acc[vi]
        a[0] += c[0] * w
        a[1] += c[1] * w
        a[2] += c[2] * w
        a[3] += (c[3] if len(c) > 3 else 1.0) * w
        cnt[vi] += w
    out = []
    for i in range(n_verts):
        if cnt[i] <= 0.0:
            out.append((0.0, 0.0, 0.0, 1.0))
        else:
            a = acc[i]
            out.append((a[0] / cnt[i], a[1] / cnt[i], a[2] / cnt[i], a[3] / cnt[i]))
    return out


def loop_colors_from_point_colors(point_colors, loop_vertex_indices):
    """정점 대표색 → 루프 색(그대로 복사)."""
    return [point_colors[vi] for vi in loop_vertex_indices]


def hl_from_weights(weights, groups, thr=0.35):
    """정점의 본/근육 가중치 → (r, g, b, 1) hl 색.

    `groups` 예: {"r": ["GLUTES"], "g": ["CORE"], "b": ["JOINTS"]}.
    몸 hl 색이 비어 있을 때(스크립트가 아직 안 채웠을 때)의 대체 경로.
    """
    def has(names):
        return any(weights.get(n, 0.0) > thr for n in names)
    return (1.0 if has(groups.get("r", [])) else 0.0,
            1.0 if has(groups.get("g", [])) else 0.0,
            1.0 if has(groups.get("b", [])) else 0.0,
            1.0)


def is_lit(color, eps=1.0 / 255.0):
    return max(color[0], color[1], color[2]) > eps


# ---------------------------------------------------------------- 비니 제원(테스트 대상)
BEANIE_RIBS = 48                # 세로 골지 수 (36~48)
BEANIE_SEG_PER_RIB = 5          # 골지당 분할 → Subsurf 후에도 골지가 살아남는다
BEANIE_SEGMENTS = BEANIE_RIBS * BEANIE_SEG_PER_RIB
BEANIE_PANELS = 6               # 크라운 6패널 다트
BEANIE_PANEL_OFFSET_DEG = 30.0  # 앞 정중앙에 이음선이 오지 않게 30° 비껴 놓는다
BEANIE_APEX_Z = 179.12          # 두상 꼭대기 177.4 + 1.7cm (정수리 뒤쪽 여유)
BEANIE_HEM_Z = 168.05           # 귀 위 — 힙한 핏
BEANIE_SPEC = dict(              # 재질 — 매트 차콜 (플라스틱 광택 금지)
    base=(0.016, 0.018, 0.023),
    roughness=0.92, sheen=0.65, specular=0.08, metallic=0.0,
)


def beanie_rings():
    """비니 단면 제어점 `(z, rx, ry, cy, rib_amp)` — 쇼츠/포즈와 무관한 고정 제원.

    · 접힌 단: 168.10 → 172.62 (가장 넓은 접힘선) → 172.90 (안쪽으로 말림)
    · 크라운: 172.98 → 179.10. 뒤(+y)로 중심이 흘러 정수리 뒤쪽에 여유가 생긴다.
    """
    cuff = [
        (168.05, 7.42, 9.86, 1.70, 0.055),
        (168.60, 7.46, 9.92, 1.70, 0.055),
        (169.20, 7.52, 9.98, 1.70, 0.058),
        (169.85, 7.58, 10.02, 1.70, 0.058),
        (170.50, 7.62, 10.02, 1.70, 0.058),
        (171.10, 7.65, 9.98, 1.70, 0.055),
        (171.55, 7.67, 9.92, 1.70, 0.052),
        (171.80, 7.70, 9.88, 1.70, 0.050),
        (171.95, 7.72, 9.86, 1.70, 0.048),   # 접힘선(최대 폭)
        (172.10, 7.58, 9.68, 1.71, 0.030),   # 접힌 끝 — 단면이 말려 들어간다
        (172.25, 7.34, 9.36, 1.73, 0.018),
    ]
    crown = [
        (172.35, 7.16, 9.20, 1.75, 0.045),
        (172.90, 7.38, 9.24, 1.82, 0.048),
        (173.60, 7.44, 9.02, 1.92, 0.048),
        (174.30, 7.38, 8.66, 2.04, 0.048),
        (175.05, 7.12, 8.16, 2.18, 0.046),
        (175.80, 6.64, 7.48, 2.32, 0.044),
        (176.50, 5.98, 6.72, 2.50, 0.040),
        (177.20, 5.04, 5.76, 2.72, 0.036),
        (177.80, 4.06, 4.72, 2.92, 0.030),
        (178.30, 3.04, 3.56, 3.06, 0.026),
        (178.75, 1.92, 2.26, 3.14, 0.022),
        (179.05, 0.72, 0.86, 3.18, 0.018),
    ]
    return cuff + crown


def _ang_delta(a, b):
    d = abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)
    return d


def beanie_radial_offset(theta_deg, z, rib_amp):
    """골지 + 6패널 다트 + 크라운 주름의 반경 방향 변위(cm).

    · 골지: cos(48θ) — 접힌 단에서도 크라운에서도 세로로 이어진다
    · 다트: 패널 이음선(30+60k°)에 좁은 홈, 패널 가운데는 살짝 부풀린다
    · 주름: 크라운 위쪽에만 아주 약한 결
    """
    th = math.radians(theta_deg)
    d = rib_amp * math.cos(BEANIE_RIBS * th)

    crown = smoothstep(z, 172.30, 177.2)
    if crown > 0.0:
        seam_d = 1.0e9
        for k in range(BEANIE_PANELS):
            seam_d = min(seam_d, _ang_delta(theta_deg, BEANIE_PANEL_OFFSET_DEG + 60.0 * k))
        seam_d = math.degrees(seam_d)
        groove = math.exp(-(seam_d / 3.4) ** 2)
        ridge = math.exp(-((seam_d - 7.5) / 2.6) ** 2)
        d -= 0.40 * crown * groove
        d += 0.05 * crown * ridge
        d += 0.05 * crown * math.cos(math.radians(6.0 * (theta_deg - 60.0)))
        d += 0.06 * crown * smoothstep(z, 177.0, 178.8) * math.cos(
            math.radians(6.0 * (theta_deg - 60.0)) + 0.35 * (z - 177.0))
        d += 0.035 * smoothstep(z, 174.6, 176.8) * math.sin(
            math.radians(2.0 * theta_deg) + 0.9 * (z - 174.6))
    return d


# ====================================================================== 바닥
def ensure_studio_floor():
    """스튜디오 배경 통일을 위한 바닥 평면 및 그림자 수신기 보장."""
    for o in bpy.data.objects:
        if o.type == 'MESH' and ('floor' in o.name.lower() or 'ground' in o.name.lower()):
            return o
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "studio_floor"
    mat = bpy.data.materials.new("studio_floor_mat")
    mat.use_nodes = True
    bsdf = [n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    bsdf.inputs['Base Color'].default_value = (0.045, 0.048, 0.055, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.85
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.1
    floor.data.materials.append(mat)
    return floor


def _tag(obj):
    obj[GEAR_TAG] = True
    return obj


# ====================================================================== 민무늬 페이스
def apply_faceless_head(char_obj, arm, cfg=None):
    """기존 스캔 두부를 잘라내고 Planar 민무늬 두부를 심리스 이식한다(멱등).

    절단 높이를 뒤통수 166.0 까지 올린다 — 두부 껍데기(172° 근처 최대 폭)가
    남은 목 절단선을 **안쪽으로** 삼키므로 톱니 같은 절단면이 화면에 드러나지 않는다.
    """
    cfg = dict(PRESET, **(cfg or {}))
    if "faceless_head" in bpy.data.objects:
        _assign_head_material(bpy.data.objects["faceless_head"])
        return bpy.data.objects["faceless_head"]

    bm = bmesh.new()
    bm.from_mesh(char_obj.data)
    to_del = [v for v in bm.verts if (v.co.z > cfg["cut_z"])
              or (v.co.z > cfg["face_cut_z"] and v.co.y < cfg["face_cut_y"])]
    bmesh.ops.delete(bm, geom=to_del, context='VERTS')
    # 남은 귀·관자 원본 두부를 두부 껍데기 안으로 살짝 접어넣는다(겉면 지글거림 방지)
    for v in bm.verts:
        if v.co.z > 156.0 and abs(v.co.x) > 4.2:
            k = 1.0 - 0.07 * smoothstep(v.co.z, 156.0, 162.0)
            v.co.x *= k
            v.co.y = (v.co.y - 1.6) * k + 1.6
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    # 절단선 테이퍼링 — 목 끝을 두부 중심축 쪽으로 접어 넣는다
    for v in bm.verts:
        if v.is_boundary and v.co.z > cfg["taper_z"]:
            v.co.x *= cfg["taper"]
            v.co.y = v.co.y * cfg["taper"] + 0.3
    bm.to_mesh(char_obj.data)
    bm.free()
    char_obj.data.update()

    with bpy.data.libraries.load(HBM_PATH) as (data_from, data_to):
        data_to.objects = ["Head - Planar"]
    head_obj = data_to.objects[0]
    head_obj.name = "faceless_head"
    bpy.context.collection.objects.link(head_obj)
    head_obj.modifiers.clear()
    head_obj.scale = (99.0, 99.0, 99.0)
    head_obj.location = (0.0, -1.8, 164.5)
    head_obj.rotation_euler = (0.0, 0.0, 0.0)
    head_obj.parent = arm
    head_obj.matrix_parent_inverse = char_obj.matrix_parent_inverse.copy()

    vg = head_obj.vertex_groups.new(name="Head")
    vg.add(list(range(len(head_obj.data.vertices))), 1.0, 'REPLACE')
    arm_mod = head_obj.modifiers.new(name="Armature", type='ARMATURE')
    arm_mod.object = arm

    mat = head_body_material() or bpy.data.materials.get("clay")
    if mat:
        head_obj.data.materials.append(mat)
    for p in head_obj.data.polygons:
        p.use_smooth = True
    sub = head_obj.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 2
    sub.render_levels = 2
    return _tag(head_obj)


# ====================================================================== 쇼츠
def _build_quad_shorts_mesh(waist_z=105.0, crotch_z=84.5, thigh_z=71.5):
    bm = bmesh.new()
    N = 24
    trunk_rings = 7
    rings = []
    for r in range(trunk_rings):
        t = r / (trunk_rings - 1)
        z = waist_z * (1 - t) + (crotch_z + 1.5) * t
        rx = 16.0 * (1 - t) + 20.5 * t
        ry = 11.5 * (1 - t) + 13.5 * t
        ring = []
        for i in range(N):
            ang = 2.0 * math.pi * i / N
            x = rx * math.cos(ang)
            y = ry * math.sin(ang) - 0.5
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
        if r > 0:
            prev = rings[-2]
            for i in range(N):
                ni = (i + 1) % N
                bm.faces.new((prev[i], prev[ni], ring[ni], ring[i]))

    last = rings[-1]
    cb_l = bm.verts.new((0.8, 6.0, crotch_z))
    cm_l = bm.verts.new((0.8, -0.5, crotch_z - 0.5))
    cf_l = bm.verts.new((0.8, -7.0, crotch_z))

    cb_r = bm.verts.new((-0.8, 6.0, crotch_z))
    cm_r = bm.verts.new((-0.8, -0.5, crotch_z - 0.5))
    cf_r = bm.verts.new((-0.8, -7.0, crotch_z))

    bm.faces.new((last[6], cb_r, cb_l))
    bm.faces.new((cb_r, cm_r, cm_l, cb_l))
    bm.faces.new((cm_r, cf_r, cf_l, cm_l))
    bm.faces.new((cf_r, last[18], cf_l))

    def extrude_leg(top_loop, cx_target, side_sign):
        leg_rings = [top_loop]
        n_leg = len(top_loop)
        steps = 6
        for s in range(1, steps + 1):
            t = s / steps
            z = (crotch_z + 0.5) * (1 - t) + thigh_z * t
            ring = []
            for j in range(n_leg):
                ang = 2.0 * math.pi * j / n_leg
                tx = cx_target + 10.2 * math.sin(ang) * side_sign
                ty = -0.5 - 10.5 * math.cos(ang)
                p0 = top_loop[j].co
                x = p0.x * (1 - t) + tx * t
                y = p0.y * (1 - t) + ty * t
                ring.append(bm.verts.new((x, y, z)))
            leg_rings.append(ring)
            prev = leg_rings[-2]
            for j in range(n_leg):
                nj = (j + 1) % n_leg
                bm.faces.new((prev[j], prev[nj], ring[nj], ring[j]))

    left_loop = [last[i % N] for i in range(18, 31)] + [cb_l, cm_l, cf_l]
    right_loop = [last[i] for i in range(18, 5, -1)] + [cb_r, cm_r, cf_r]

    extrude_leg(left_loop, 10.8, +1.0)
    extrude_leg(right_loop, -10.8, -1.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("pro_shorts_quad_me")
    bm.to_mesh(me)
    bm.free()
    return me


# ---------------------------------------------------------------- 쇼츠 발광 파라미터
# 반바지 **위로 비치는** 발광의 톤. 맨살(허벅지 아래) 발광과 같은 색온도·채도로 이어지도록
# 실측으로 맞춘 값이다(`shared/_diag/glow_probe.py` + `glow_stats.py`, 2026-12-03).
#   dye  : 원단 base color 에 발광색을 섞는 비율(염색처럼).
#   emit : 원단이 통과시키는 발광 세기. 원단 자체를 형광등으로 만들지 않는다.
#
# 실측(600²·16 samples, 스튜디오 조명, 밑단 바로 위/아래를 맞물린 햄스트링 쌍):
#   rev.1 dye 0.30 · emit 0.35 → 원단/맨살 밝기 **1.285배** · 채도 0.676배(회백색으로 뜬 민트)
#   rev.2 dye 0.15 · emit 0.18 → 원단/맨살 밝기 **0.945배** · 채도 0.821배 · 색상차 4°
SHORTS_GLOW = dict(dye=0.15, emit=0.18)

# 반바지 밀착 스택 기본값(2026-12-03 후면 관통 수정). 캘리브레이션용 환경변수
#   FC_GEAR_DQS=0|1 (기본 1) · FC_GEAR_OFFSET=<cm> (기본 0.32) · FC_GEAR_SUB=<0..2>
SHORTS_FIT = dict(dqs=True, offset=0.32, sub=1, polish_f=0.5, polish_i=6,
                  fit_offset=0.34, fit_tol=0.05, min_gap=0.12, use_shrink=False)


def _glow_param(key):
    """환경변수(FC_SHORTS_DYE/EMIT)로 캘리브레이션 중 덮어쓰기, 없으면 기본값."""
    env = os.environ.get("FC_SHORTS_" + key.upper())
    return float(env) if env else float(SHORTS_GLOW[key])


def _env_float(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return float(default)


def _shorts_material():
    """심리스 컴프레션 쇼츠 재질 — hl(빨강/초록/호박)이 **천을 통해 비치는** 발광.

    발광을 Emission 셰이더로 더하면 천이 형광등이 된다(01 스쿼트에서 하체가 새초록 덩어리).
    그래서 ① Base Color 에 발광색을 섞고(염색처럼) ② Principled Emission 으로 낮은 세기만
    더한다 — 근육 코딩 프리셋(body_material.coding_material)과 같은 원리.

    **재질 덩어리(mat)는 재사용하고 노드만 새로 만든다** — 구워진 블렌드의 pro_shorts 는
    이미 이 재질을 물고 있어서, 덩어리를 새로 만들면 파라미터 변경이 화면에 반영되지 않는다
    (2026-12-03 dye/emit 캘리브레이션이 0.30/0.35 에 머물던 원인).
    """
    mat = bpy.data.materials.get("pro_shorts_mat")
    if mat is None:
        mat = bpy.data.materials.new("pro_shorts_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    nodes, links = nt.nodes, nt.links

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs['Base Color'].default_value = (0.030, 0.032, 0.038, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.66
    # 매트 원단 — 시인·스펙큘러를 낮춘다. 흰 하이라이트가 발광 위에 앉으면 초록이 민트로 뜬다.
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.12
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = 0.10

    col_attr = nodes.new("ShaderNodeAttribute")
    col_attr.attribute_name = "hl"
    sep = nodes.new("ShaderNodeSeparateColor")
    links.new(col_attr.outputs["Color"], sep.inputs["Color"])

    tint_green = nodes.new("ShaderNodeRGB")
    tint_green.outputs[0].default_value = (0.05, 1.0, 0.28, 1.0)
    tint_red = nodes.new("ShaderNodeRGB")
    tint_red.outputs[0].default_value = (1.0, 0.10, 0.06, 1.0)
    tint_amber = nodes.new("ShaderNodeRGB")
    tint_amber.outputs[0].default_value = (1.0, 0.62, 0.16, 1.0)

    # 색 선택: 초록 → 빨강 (R 채널이 팩터)
    mix_rg = nodes.new("ShaderNodeMix")
    mix_rg.data_type = "RGBA"
    links.new(sep.outputs["Red"], mix_rg.inputs[0])
    links.new(tint_green.outputs[0], mix_rg.inputs[6])
    links.new(tint_red.outputs[0], mix_rg.inputs[7])
    # 호박(B) 채널을 다시 섞는다
    mix_all = nodes.new("ShaderNodeMix")
    mix_all.data_type = "RGBA"
    links.new(sep.outputs["Blue"], mix_all.inputs[0])
    links.new(mix_rg.outputs[2], mix_all.inputs[6])
    links.new(tint_amber.outputs[0], mix_all.inputs[7])

    # 세기 = max(R, G, B)
    mx = nodes.new("ShaderNodeMath")
    mx.operation = 'MAXIMUM'
    links.new(sep.outputs["Red"], mx.inputs[0])
    links.new(sep.outputs["Green"], mx.inputs[1])
    mx2 = nodes.new("ShaderNodeMath")
    mx2.operation = 'MAXIMUM'
    links.new(mx.outputs[0], mx2.inputs[0])
    links.new(sep.outputs["Blue"], mx2.inputs[1])

    # Base Color = fabric ⊕ tint (염색 비율 × 세기)
    dye = nodes.new("ShaderNodeMath")
    dye.operation = 'MULTIPLY'
    dye.inputs[1].default_value = _glow_param("dye")
    links.new(mx2.outputs[0], dye.inputs[0])
    base_mix = nodes.new("ShaderNodeMix")
    base_mix.data_type = "RGBA"
    links.new(dye.outputs[0], base_mix.inputs[0])
    base_mix.inputs[6].default_value = (0.030, 0.032, 0.038, 1.0)
    links.new(mix_all.outputs[2], base_mix.inputs[7])
    links.new(base_mix.outputs[2], bsdf.inputs["Base Color"])

    # Emission — 천을 통과한 빛
    if "Emission Color" in bsdf.inputs:
        links.new(mix_all.outputs[2], bsdf.inputs["Emission Color"])
        em = nodes.new("ShaderNodeMath")
        em.operation = 'MULTIPLY'
        em.inputs[1].default_value = _glow_param("emit")
        links.new(mx2.outputs[0], em.inputs[0])
        links.new(em.outputs[0], bsdf.inputs["Emission Strength"])
    return mat


def _band_material():
    """허리밴드 — 같은 쇼츠 표면 위 재질 구역(뜸 없음). 가로 늑골 요철."""
    mat = bpy.data.materials.get("pro_band_mat")
    if mat:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new("pro_band_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = [n for n in nodes if n.type == 'BSDF_PRINCIPLED'][0]
    bsdf.inputs['Base Color'].default_value = (0.045, 0.047, 0.054, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.80
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.18
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = 0.40
    tex = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'Z'
    wave.inputs['Scale'].default_value = 6.0
    wave.inputs['Distortion'].default_value = 1.2
    bump = nodes.new("ShaderNodeBump")
    bump.inputs['Strength'].default_value = 0.35
    bump.inputs['Distance'].default_value = 0.02
    links.new(tex.outputs['Object'], wave.inputs['Vector'])
    links.new(wave.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def apply_pro_shorts(char_obj, waist_z=105.0, thigh_z=71.5, rebuild=False, cfg=None,
                     posed_fit=None):
    """고장력 심리스 쿼드 컴프레션 쇼츠 (+ 같은 표면의 허리밴드 재질 구역).

    순서: Subsurf(굽기 전) → Shrinkwrap(몸에 밀착) → Smooth → Armature → Shrinkwrap(포즈 후 보정) → Solidify.
    Armature 를 두 번째 Shrinkwrap **앞**에 두어 깊은 고관절 굴곡(01·04)에서도 천이 몸을 뚫지 않는다.
    """
    cfg = dict(PRESET, **(cfg or {}))
    if posed_fit is None:
        posed_fit = os.environ.get("FC_GEAR_FIT", "posed") == "posed"
    if "pro_shorts" in bpy.data.objects and not rebuild:
        return bpy.data.objects["pro_shorts"]

    for name in ("pro_shorts", "pro_waistband"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    arm = None
    for m in char_obj.modifiers:
        if m.type == 'ARMATURE':
            arm = m.object
            break

    shorts_me = _build_quad_shorts_mesh(waist_z=waist_z, crotch_z=84.5, thigh_z=thigh_z)
    shorts_obj = bpy.data.objects.new("pro_shorts", shorts_me)
    bpy.context.collection.objects.link(shorts_obj)

    sub_pre = shorts_obj.modifiers.new("SubPre", 'SUBSURF')
    sub_pre.levels = 2
    sub_pre.render_levels = 2
    bpy.context.view_layer.objects.active = shorts_obj
    shorts_obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier="SubPre")

    # 1단계 밀착을 **굽는다** — 가중치 이식은 반드시 밀착된 좌표에서 해야 한다.
    # (밀착 전 좌표는 몸에서 3~10cm 떠 있어서 엉덩이·사타구니 정점이 허벅지가 아니라
    #  골반 가중치를 받고, 깊은 스쿼트에서 다리통이 골반으로 말려 들어갔다)
    shorts_obj.parent = arm if arm else char_obj.parent
    shorts_obj.matrix_parent_inverse = char_obj.matrix_parent_inverse.copy()
    fit1 = shorts_obj.modifiers.new("Shrink1", 'SHRINKWRAP')
    fit1.target = char_obj
    fit1.wrap_method = 'NEAREST_SURFACEPOINT'
    fit1.wrap_mode = 'OUTSIDE_SURFACE'
    fit1.offset = 0.40
    bpy.ops.object.modifier_apply(modifier="Shrink1")
    smooth1 = shorts_obj.modifiers.new("Smooth", 'SMOOTH')
    smooth1.factor = 0.65
    smooth1.iterations = 6
    bpy.ops.object.modifier_apply(modifier="Smooth")

    # KDTree (최근접 정점 폴백)
    kd = kdtree.KDTree(len(char_obj.data.vertices))
    for i, v in enumerate(char_obj.data.vertices):
        kd.insert(v.co, i)
    kd.balance()
    bone_names = {b.name for b in arm.data.bones} if arm else set()
    bone_gidx = {g.index for g in char_obj.vertex_groups if g.name in bone_names}

    for vg in char_obj.vertex_groups:
        shorts_obj.vertex_groups.new(name=vg.name)
    if "hl" not in shorts_obj.data.color_attributes:
        attr = shorts_obj.data.color_attributes.new(name="hl", type='BYTE_COLOR', domain='CORNER')
        for d in attr.data:
            d.color = (0.0, 0.0, 0.0, 1.0)

    # 정점 가중치 이식 — 몸 표면에 투영한 점의 **면 정점들을 거리 가중으로 섞는다**.
    # 최근접 정점 하나를 베끼면 에코르셰(근육 띠가 겹친 메시)의 안쪽 띠 정점을 집어
    # 엉뚱한 뼈 가중치가 붙어 깊은 굴곡에서 천이 찢어진다.
    body_me = char_obj.data
    surf = BVHTree.FromPolygons([tuple(v.co) for v in body_me.vertices],
                                [tuple(p.vertices) for p in body_me.polygons])
    for sv in shorts_obj.data.vertices:
        loc, nor, pidx, dist = surf.find_nearest(sv.co)
        if loc is None:
            _, idx, _ = kd.find(sv.co)
            loc = body_me.vertices[idx].co
            pidx = None
        ws = {}
        if pidx is not None:
            for vi in body_me.polygons[pidx].vertices:
                dv = (body_me.vertices[vi].co - loc).length + 1e-3
                wgt = 1.0 / (dv * dv)
                for g in body_me.vertices[vi].groups:
                    if g.group in bone_gidx and g.weight > 0:
                        ws[g.group] = ws.get(g.group, 0.0) + g.weight * wgt
        tot = sum(ws.values())
        if tot <= 1e-9:
            continue
        for gi, wgt in ws.items():
            shorts_obj.vertex_groups[gi].add([sv.index], wgt / tot, 'REPLACE')

    shorts_obj.parent = arm if arm else char_obj.parent
    shorts_obj.matrix_parent_inverse = char_obj.matrix_parent_inverse.copy()

    if posed_fit:
        # 포즈 후 보정: Armature 로 몸과 같이 변형한 뒤 Shrink2 가 **그 포즈의 몸 표면**에
        # 다시 밀착한다. 04 벤치의 패드 압축(pad_contact)처럼 렌더 중에 몸 메시가 더
        # 변형되는 종목에서도 천이 살을 뚫지 않는다.
        if arm:
            arm_mod = shorts_obj.modifiers.new("Armature", 'ARMATURE')
            arm_mod.object = arm
        # 천의 스킨을 몸과 같은 DQS 로 — LBS 로 두면 깊은 굴곡에서 둔근이 천을 뚫는다.
        arm_mod.use_deform_preserve_volume = True
        sw2 = shorts_obj.modifiers.new("Shrink2", 'SHRINKWRAP')
        sw2.target = char_obj
        sw2.wrap_method = 'NEAREST_SURFACEPOINT'
        sw2.wrap_mode = 'OUTSIDE_SURFACE'
        sw2.offset = 0.32
    else:
        if arm:
            arm_mod = shorts_obj.modifiers.new("Armature", 'ARMATURE')
            arm_mod.object = arm
            arm_mod.use_deform_preserve_volume = True

    sol = shorts_obj.modifiers.new("Solidify", 'SOLIDIFY')
    sol.thickness = 0.25
    sol.offset = 1.0
    sol.use_rim = True

    for f in shorts_obj.data.polygons:
        f.use_smooth = True

    shorts_me.materials.append(_shorts_material())
    shorts_me.materials.append(_band_material())

    # 허리밴드 = 같은 표면 위 재질 구역 (별도 오브젝트 없음 → 뜸 불가능)
    band_z = waist_z - cfg["band_h"]
    n_band = 0
    for poly in shorts_me.polygons:
        cz = sum(shorts_me.vertices[v].co.z for v in poly.vertices) / len(poly.vertices)
        if cz > band_z:
            poly.material_index = 1
            n_band += 1
    shorts_obj["band_faces"] = n_band
    shorts_obj["waist_z"] = float(waist_z)
    return _tag(shorts_obj)


# ====================================================================== hl 투과
def _object_coords(obj):
    return [tuple(v.co) for v in obj.data.vertices]


def _map_shorts_to_char(char_obj, shorts_obj, cache_key="_char_vmap"):
    """쇼츠 정점 → 몸 정점 인덱스 (몸 표면에 BVH 투영 후 최근접 정점).

    정점 인덱스로 바로 근접을 찾으면 천이 몸에서 2~3cm 떠 있어 엉뚱한 근육(예: 허벅지→둔근)에
    붙는다. 표면에 먼저 투영한 뒤 그 점의 최근접 정점을 쓰면 부위가 정확히 맞는다.
    """
    cached = shorts_obj.get(cache_key)
    if cached is not None and len(cached) == len(shorts_obj.data.vertices):
        return list(cached)

    body_me = char_obj.data
    verts = [char_obj.matrix_world @ v.co for v in body_me.vertices]
    polys = [tuple(p.vertices) for p in body_me.polygons]
    bvh = BVHTree.FromPolygons(verts, polys)
    kd = kdtree.KDTree(len(verts))
    for i, co in enumerate(verts):
        kd.insert(co, i)
    kd.balance()

    out = []
    for v in shorts_obj.data.vertices:
        p = shorts_obj.matrix_world @ v.co
        loc, nor, idx, dist = bvh.find_nearest(p)
        if loc is None:
            _, ci, _ = kd.find(p)
        else:
            _, ci, _ = kd.find(loc)
        out.append(ci)
    shorts_obj[cache_key] = out
    return out


def smooth_vertex_colors(colors, edges, n_verts, iters=3, self_w=0.5):
    """정점 색을 이웃 평균으로 부드럽게 한다(순수 함수).

    부위 경계가 면 단위로 톱니처럼 끊기지 않고 발광이 천 위로 번지듯 보이게 한다.
    """
    nbr = [[] for _ in range(n_verts)]
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    cur = [tuple(c) for c in colors]
    for _ in range(max(0, int(iters))):
        nxt = []
        for i in range(n_verts):
            if not nbr[i]:
                nxt.append(cur[i])
                continue
            k = len(nbr[i])
            r = sum(cur[j][0] for j in nbr[i]) / k
            g = sum(cur[j][1] for j in nbr[i]) / k
            b = sum(cur[j][2] for j in nbr[i]) / k
            a = sum((cur[j][3] if len(cur[j]) > 3 else 1.0) for j in nbr[i]) / k
            nxt.append((cur[i][0] * self_w + r * (1 - self_w),
                        cur[i][1] * self_w + g * (1 - self_w),
                        cur[i][2] * self_w + b * (1 - self_w),
                        cur[i][3] * self_w + a * (1 - self_w)))
        cur = nxt
    return cur


def sync_shorts_hl(char_obj, shorts_obj=None, thr=0.35, groups=None, smooth_iters=3):
    """몸 hl 색을 쇼츠(루프 도메인)로 정확히 투과시킨다.

    · 몸 hl 이 하나라도 켜져 있으면 그 색을 정점 대표색으로 정규화해 복사
    · 전부 꺼져 있으면 정점 가중치(`groups`)로 대체 계산
    반환: dict(n_loop, n_lit)
    """
    shorts_obj = shorts_obj or bpy.data.objects.get("pro_shorts")
    if shorts_obj is None:
        return None
    me = shorts_obj.data
    attr = me.color_attributes.get("hl")
    if attr is None:
        attr = me.color_attributes.new(name="hl", type='BYTE_COLOR', domain='CORNER')
    if attr.domain != 'CORNER' or attr.data_type not in ('BYTE_COLOR', 'FLOAT_COLOR'):
        me.color_attributes.remove(attr)
        attr = me.color_attributes.new(name="hl", type='BYTE_COLOR', domain='CORNER')

    loops = [0] * len(me.loops)
    me.loops.foreach_get("vertex_index", loops)

    src = char_obj.data.color_attributes.get("hl")
    point_colors = None
    lit = 0
    if src is not None:
        if src.domain == 'POINT':
            point_colors = [tuple(d.color) for d in src.data]
        else:
            cl = [0] * len(char_obj.data.loops)
            char_obj.data.loops.foreach_get("vertex_index", cl)
            point_colors = point_colors_from_corner_colors(
                [tuple(d.color) for d in src.data], cl, len(char_obj.data.vertices))
        lit = sum(1 for c in point_colors if is_lit(c))

    if not lit:
        groups = groups or {"r": [], "g": [], "b": []}
        idx = {g.name: g.index for g in char_obj.vertex_groups}
        point_colors = []
        for v in char_obj.data.vertices:
            w = {n: 0.0 for n in idx}
            for g in v.groups:
                for n, i in idx.items():
                    if i == g.group:
                        w[n] = g.weight
                        break
            point_colors.append(hl_from_weights(w, groups, thr))
        lit = sum(1 for c in point_colors if is_lit(c))

    vmap = _map_shorts_to_char(char_obj, shorts_obj)
    me_v = shorts_obj.data
    vcols = [point_colors[vmap[i]] for i in range(len(me_v.vertices))]
    if smooth_iters:
        edges = [(e.vertices[0], e.vertices[1]) for e in me_v.edges]
        vcols = smooth_vertex_colors(vcols, edges, len(me_v.vertices), iters=smooth_iters)
    n_lit = 0
    for i, lv in enumerate(loops):
        c = vcols[lv]
        attr.data[i].color = (c[0], c[1], c[2], 1.0)
        if is_lit(c):
            n_lit += 1
    return {"n_loop": len(loops), "n_lit": n_lit, "char_lit": lit}


def gear_fit_report(char_obj, shorts_obj=None, tol_pen=0.05, tol_gap=1.2):
    """현재 포즈(평가된 메시)에서 쇼츠가 몸을 뚫거나 떠 있는 정도를 잰다.

    반환: dict(pen=관통 정점 수, gap=1.2cm 넘게 뜬 정점 수, min/max/mean cm)
    단위는 cm (음수 = 몸 안쪽).
    """
    if not _HAS_BPY:
        return None
    shorts_obj = shorts_obj or bpy.data.objects.get("pro_shorts")
    if shorts_obj is None:
        return None
    deps = bpy.context.evaluated_depsgraph_get()

    def ev(o):
        e = o.evaluated_get(deps)
        me = e.to_mesh()
        V = [tuple(o.matrix_world @ v.co) for v in me.vertices]
        F = [tuple(p.vertices) for p in me.polygons]
        e.to_mesh_clear()
        return V, F

    CV, CF = ev(char_obj)
    SV, _ = ev(shorts_obj)
    bvh = BVHTree.FromPolygons(CV, CF)
    ds = []
    for p in SV:
        loc, nor, idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        ds.append((Vector(p) - loc).dot(nor) * 100.0)      # m → cm
    if not ds:
        return None
    segs = _limb_dirs(char_obj)
    inside = 0
    if segs:
        for p in SV:
            u = _axis_outward(p, segs)
            if u is None:
                continue
            # 축 쪽으로 쏜 레이의 교차 횟수 홀짝 = 몸 안/밖 (노멀 비의존)
            o = Vector(p) - u * 1e-4
            d = -u
            n, hit = 0, None
            while n < 12:
                r = bvh.ray_cast(o, d)
                if r[0] is None:
                    break
                n += 1
                o = r[0] + d * 1e-4
            if n % 2 == 1:
                inside += 1
    return dict(n=len(ds), pen=sum(1 for d in ds if d < -tol_pen), inside=int(inside),
                gap=sum(1 for d in ds if d > tol_gap),
                min=round(min(ds), 2), max=round(max(ds), 2),
                mean=round(sum(ds) / len(ds), 2))


def shorts_deform_stack(char_obj=None, shorts_obj=None, offset=None, dqs=None, sub=None,
                       use_shrink=None):
    """쇼츠 변형 스택 정본 — Armature(DQS) → Shrinkwrap(OUTSIDE_SURFACE) → Solidify.

    왜 공용 모듈인가(2026-12-03 `07` 후면 흰 얼룩): 몸(`char1`)의 Armature 는
    **preserve_volume(DQS)** 로 꺼져 있고 쇼츠는 기본 LBS 였다. 깊은 고관절 굴곡에서
    DQS 는 둔근·허리 볼륨을 유지하는데 LBS 천은 접혀 들어가, 엉덩이 살이 천을 뚫고
    나왔다(07 후면 힙 외측 흰 패치). 천의 스킨을 몸과 **같은 DQS** 로 맞추는 것이
    근본 수정이다. 그 위에 포즈 후 Shrinkwrap 이 그 포즈의 몸 표면에 다시 밀착해
    남은 오차를 지운다.

    순서 규칙:
      · Subsurf 는 **굽기 전**(밀착·가중치 이식이 해상도 위에서) — 여기서는 이미 구운
        메시에 적용할 수 없으므로 건드리지 않는다(`apply_pro_shorts` 가 담당).
      · Armature 는 Shrinkwrap **앞** — 포즈가 변형한 몸에 밀착해야 한다.
      · Solidify 는 맨 뒤 — 밀착된 셸 바깥으로 두께를 준다.

    구워진 블렌드에도 **멱등**으로 적용된다(순서만 바로잡고 값만 갱신).
    """
    if not _HAS_BPY:
        return None
    char_obj = char_obj or bpy.data.objects.get("char1")
    shorts_obj = shorts_obj or bpy.data.objects.get("pro_shorts")
    if char_obj is None or shorts_obj is None:
        return None
    if shorts_obj.get("fit_baked"):
        # 이미 포즈 상태로 구워진 셸 — 스택을 다시 붙이면 변형·솔리디파이가 두 번 들어간다.
        return dict(baked=True, skipped=True)
    offset = _env_float("FC_GEAR_OFFSET", SHORTS_FIT["offset"] if offset is None else offset)
    dqs = (os.environ.get("FC_GEAR_DQS", "1") == "1") if dqs is None else bool(dqs)
    sub = int(_env_float("FC_GEAR_SUB", SHORTS_FIT["sub"] if sub is None else sub))

    body_arm = next((m for m in char_obj.modifiers if m.type == 'ARMATURE'), None)
    arm_mod = next((m for m in shorts_obj.modifiers if m.type == 'ARMATURE'), None)
    if arm_mod is None and body_arm is not None:
        arm_mod = shorts_obj.modifiers.new("Armature", 'ARMATURE')
        arm_mod.object = body_arm.object
    if arm_mod is not None:
        arm_mod.object = body_arm.object if body_arm is not None else arm_mod.object
        # 몸과 같은 스킨 모드 — 이 한 줄이 07 후면 힙 관통의 원인이었다.
        arm_mod.use_deform_preserve_volume = bool(dqs)

    sw = next((m for m in shorts_obj.modifiers if m.type == 'SHRINKWRAP'), None)
    if sw is None:
        sw = shorts_obj.modifiers.new("Shrink2", 'SHRINKWRAP')
    sw.target = char_obj
    sw.wrap_method = 'NEAREST_SURFACEPOINT'
    sw.wrap_mode = 'OUTSIDE_SURFACE'
    sw.offset = float(offset)
    use_shrink = SHORTS_FIT["use_shrink"] if use_shrink is None else bool(use_shrink)
    if os.environ.get("FC_GEAR_SHRINK") is not None:
        use_shrink = os.environ["FC_GEAR_SHRINK"] == "1"
    # 기하 고정(finalize_gear)을 쓰면 Shrinkwrap 은 **끈다** — 모든 정점을 몸 표면에
    # 스냅하면 허리통·다리통 두 층이 같은 표면에 겹쳐 천이 자체 교차한다.
    sw.show_viewport = sw.show_render = bool(use_shrink)

    sol = next((m for m in shorts_obj.modifiers if m.type == 'SOLIDIFY'), None)
    if sol is None:
        sol = shorts_obj.modifiers.new("Solidify", 'SOLIDIFY')
        sol.thickness = 0.25
        sol.offset = 1.0
        sol.use_rim = True

    # 순서: Armature → Smooth(주름 정리) → (Subsurf) → Shrinkwrap → Solidify
    polish = next((m for m in shorts_obj.modifiers if m.type == 'SMOOTH'), None)
    if polish is None:
        polish = shorts_obj.modifiers.new("Polish", 'SMOOTH')
    polish.factor = float(os.environ.get("FC_GEAR_POLISH_F", SHORTS_FIT["polish_f"]))
    polish.iterations = int(os.environ.get("FC_GEAR_POLISH_I", SHORTS_FIT["polish_i"]))
    order = [arm_mod, polish, sw, sol]
    if sub > 0:
        ss = next((m for m in shorts_obj.modifiers if m.type == 'SUBSURF'), None)
        if ss is None:
            ss = shorts_obj.modifiers.new("SubFit", 'SUBSURF')
        ss.levels = ss.render_levels = int(sub)
        order = [arm_mod, polish, ss, sw, sol]
    for i, m in enumerate(mm for mm in order if mm is not None):
        if shorts_obj.modifiers.find(m.name) == i:
            continue
        with bpy.context.temp_override(object=shorts_obj, active_object=shorts_obj,
                                       selected_objects=[shorts_obj],
                                       selected_editable_objects=[shorts_obj]):
            bpy.ops.object.modifier_move_to_index(modifier=m.name, index=i)
    return dict(dqs=bool(dqs), offset=float(offset), sub=int(sub),
                order=[m.name for m in shorts_obj.modifiers])


def _body_bvh(char_obj):
    """포즈된 몸(char1)의 평가 메시 BVH (월드 좌표)."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = char_obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = char_obj.matrix_world
    V = [tuple(mw @ v.co) for v in me.vertices]
    F = [tuple(p.vertices) for p in me.polygons]
    ev.to_mesh_clear()
    return BVHTree.FromPolygons(V, F), V


def _limb_dirs(char_obj):
    """골반·다리 뼈 축 목록(월드) — 천을 밀어낼 **방향**을 해부 축에서 잡는다.

    거리장 기울기·면 노멀은 이 메시에서 믿을 수 없다(에코르셰 안쪽 띠·뒤집힌 면).
    반바지는 골반·넙다리 둘레의 원통이므로 "뼈 축에서 바깥" 이라는 기하학적 사실이
    정답에 가장 가깝고, 어떤 포즈에서도 흔들리지 않는다.
    """
    arm = None
    for m in char_obj.modifiers:
        if m.type == 'ARMATURE' and m.object is not None:
            arm = m.object
            break
    if arm is None:
        return []
    mw = arm.matrix_world

    def J(n):
        b = arm.pose.bones.get(n)
        return (mw @ b.head) if b else None

    segs = []
    for a, b in (("Hips", "Spine01"), ("Spine01", "Spine"),
                 ("LeftUpLeg", "LeftLeg"), ("RightUpLeg", "RightLeg"),
                 ("Hips", "LeftUpLeg"), ("Hips", "RightUpLeg")):
        pa, pb = J(a), J(b)
        if pa is not None and pb is not None:
            segs.append((pa.copy(), pb.copy()))
    return segs


def _axis_outward(p, segs, fallback=None):
    best = None
    for a, b in segs:
        ab = b - a
        L2 = ab.dot(ab)
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, (Vector(p) - a).dot(ab) / L2))
        q = a + ab * t
        d = (Vector(p) - q).length
        if best is None or d < best[0]:
            best = (d, q)
    if best is None:
        return Vector(fallback) if fallback is not None else None
    v = Vector(p) - best[1]
    if v.length < 1e-9:
        return Vector(fallback) if fallback is not None else None
    return v.normalized()


def _gradient_outward(bvh, q, step):
    """표면점 q 에서 거리장 기울기로 **바깥 방향**을 잡는다 — 면 노멀·패리티 둘 다
    못 믿는 메시(char1 은 에코르셰 안쪽 띠가 섞여 노멀이 뒤집혀 있고 수밀하지도 않다)에서도
    "어느 쪽으로 가면 표면에서 멀어지는가" 만으로 방향이 나온다."""
    acc = Vector()
    for ax in range(3):
        for sgn in (1.0, -1.0):
            d = [0.0, 0.0, 0.0]
            d[ax] = sgn * step
            p = Vector(tuple(q)) + Vector(d)
            hit = bvh.find_nearest(p)
            if hit[0] is None:
                continue
            acc += Vector(d).normalized() * (float(hit[3]) - step)
    if acc.length < 1e-9:
        return None
    return acc.normalized()


def _robust_outward(bvh, q, radius, fallback=None):
    """주변 면 노멀 다수결로 **바깥 방향**을 잡는다 — char1 은 에코르셰 안쪽 띠 때문에
    국소적으로 노멀이 뒤집힌 면이 섞임(07 힙 외측이 그렇다). 단일 면 노멀을 믿으면
    천이 몸 안으로 말린다. 반경 안 면들을 모아 서로 반대인 놈은 빼고 합성한다."""
    hits = bvh.find_nearest_range(q, radius)
    if not hits:
        return Vector(fallback) if fallback is not None else None
    ns = [Vector(h[1]) for h in hits if h[1] is not None]
    if not ns:
        return Vector(fallback) if fallback is not None else None
    acc = Vector()
    for n in ns:
        acc += n if acc == Vector() or n.dot(acc) >= 0 else -n
    if acc.length < 1e-9:
        return Vector(fallback) if fallback is not None else None
    return acc.normalized()


def _inside_parity(bvh, p, dirs=None, eps=1e-5):
    """레이 패리티로 몸 **안쪽** 여부 — 면 노멀을 믿을 수 없는 메시(char1 은 에코르셰
    안쪽 띠까지 들어 있어 노멀 기준 판정이 뒤집힘)에서도 동작한다. 6방향 다수결."""
    if dirs is None:
        dirs = [Vector(d).normalized() for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                                 (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    votes = 0
    for d in dirs:
        o = Vector(p) + d * eps
        n = 0
        while n <= 32:
            r = bvh.ray_cast(o, d)
            if r[0] is None:
                break
            n += 1
            o = r[0] + d * 1e-4
        votes += 1 if n % 2 else -1
    return votes > 0


def fit_shorts_to_body(char_obj=None, shorts_obj=None, offset=None, tol=None, smooth_iters=2,
                       verbose=False):
    """포즈된 몸 기준으로 쇼츠 셸을 **기하학적으로** 고정한다(노멀 비의존).

    왜(2026-12-03 07 후면 흰 얼룩): Shrinkwrap 의 OUTSIDE_SURFACE 는 **면 노멀 방향**으로
    밀어낸다. char1 은 에코르셰 안쪽 띠 때문에 힙·둔근에서 노멀이 뒤집힌 면이 섞여 있어
    (`bmesh.recalc` 로 재면 24만 면 중 7.2만 면이 뒤집힘 판정), 그 지점만 천이 몸 **안으로**
    밀려 들어가 살이 천을 뚫고 나왔다(엉덩이 위 5 mm · 83정점).

    그래서 마지막 한 단계를 노멀 대신 **레이 패리티(안/밖)** 로 한다:
      · 최근접 표면점까지 거리가 offset 보다 작은 정점만 후보
      · 후보는 패리티로 안/밖을 정하고, 표면점에서 **밖으로** offset 만큼 띄운다
      · 옮긴 정점 주변만 가볍게 스무딩해 계단을 없앤다(뜸이 생기지 않게 최소 반복)

    스택을 **구워서**(modifier 적용) 정점을 고치므로 렌더에 그대로 반영된다. 원본은
    `pro_shorts_src` 로 숨겨 두고, 새 오브젝트가 `pro_shorts` 이름을 이어받는다(멱등).
    """
    if not _HAS_BPY:
        return None
    char_obj = char_obj or bpy.data.objects.get("char1")
    shorts_obj = shorts_obj or bpy.data.objects.get("pro_shorts")
    if char_obj is None or shorts_obj is None:
        return None
    if shorts_obj.get("fit_baked"):
        return dict(baked=True, moved=int(shorts_obj.get("fit_moved", 0)))
    offset = _env_float("FC_GEAR_FIT_OFFSET", 0.34 if offset is None else offset)
    tol = _env_float("FC_GEAR_FIT_TOL", 0.05 if tol is None else tol)
    min_gap = _env_float("FC_GEAR_FIT_MIN_GAP", SHORTS_FIT["min_gap"])

    # ① 포즈 상태 그대로 굽기 (Armature → Shrinkwrap → Solidify 전부 적용)
    bpy.context.view_layer.update()                 # 모디파이어 플래그 변경을 평가기에 반영
    deps = bpy.context.evaluated_depsgraph_get()
    ev = shorts_obj.evaluated_get(deps)
    me_new = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
    me_new.name = "pro_shorts_fit_me"
    fit = bpy.data.objects.new("pro_shorts_fit", me_new)
    bpy.context.collection.objects.link(fit)
    fit.matrix_world = shorts_obj.matrix_world.copy()

    # ② 기하 클램프
    bvh, BV = _body_bvh(char_obj)
    mw = fit.matrix_world
    inv = mw.inverted()
    # ★ 모델은 cm 로 저작되고 Armature 가 0.01 스케일을 건다(로컬 1 = 1 cm, 월드 1 = 1 m).
    #   offset 은 로컬(cm) 기준 값이므로 월드 거리로 바꿔 비교해야 한다.
    sc = abs(float(mw.to_scale().x)) or 1.0
    off_w = offset * sc
    gap_w = min_gap * sc
    loc = [mw @ v.co for v in me_new.vertices]
    moved, inside_n = 0, 0
    step = max(off_w, 1e-3)
    segs = _limb_dirs(char_obj)
    for i, p in enumerate(loc):
        q, nor, idx, d = bvh.find_nearest(tuple(p))
        if q is None or d > off_w * 2.5:
            continue
        if d >= off_w * 0.98:
            continue                    # 이미 충분히 밖 — 천의 모양 그대로 둔다(뜸·겹침 방지)
        # 바깥 방향: ① 골반·다리 뼈 축에서 바깥(해부 축) → ② 거리장 기울기 → ③ 다수결 노멀
        u = _axis_outward(p, segs) if segs else None
        if u is None:
            u = _gradient_outward(bvh, q, step * 0.5)
        if u is None:
            u = _robust_outward(bvh, q, off_w * 6.0, fallback=nor)
        if u is None:
            continue
        vv = Vector(tuple(p))
        if (vv - Vector(tuple(q))).dot(u) < 0:
            inside_n += 1
        loc[i] = Vector(tuple(q)) + u * off_w
        moved += 1

    # ③ 바깥 방향 레이로 **가장 바깥 면**(근육 리본·에코르셰 돌출부)까지 밀어낸다.
    #    최근접점은 몸 안쪽 층일 수 있어(07 힙에서 1 cm 깊이의 내층을 잡았다) 천이
    #    바깥 껍질을 못 넘는다. 축 방향으로 쏘아 마지막 교차면 바깥으로 올린다.
    if segs:
        for _ in range(3):
            n_fix = 0
            for i, p in enumerate(loc):
                u = _axis_outward(p, segs)
                if u is None:
                    continue
                hit = bvh.ray_cast(Vector(tuple(p)) + u * (off_w * 0.2), u)
                if hit[0] is None:
                    continue
                t = (hit[0] - Vector(tuple(p))).length
                if t > off_w * 0.2 + 1e-6 and t < 0.014:
                    loc[i] = Vector(tuple(hit[0])) + u * off_w
                    n_fix += 1
                    moved += 1
            if n_fix == 0:
                break

    if moved:
        # 옮긴 정점 + 1링 이웃만 스무딩(계단 제거). 전체 스무딩은 밀착을 망친다.
        nbr = [[] for _ in range(len(loc))]
        for e in me_new.edges:
            a, b = e.vertices
            nbr[a].append(b)
            nbr[b].append(a)
        hot = {i for i in range(len(loc)) if (loc[i] - (mw @ me_new.vertices[i].co)).length > 1e-7}
        for _ in range(int(smooth_iters)):
            newloc = list(loc)
            ring = set(hot)
            for i in hot:
                ring.update(nbr[i])
            for i in ring:
                if not nbr[i]:
                    continue
                avg = sum((loc[j] for j in nbr[i]), Vector()) / len(nbr[i])
                newloc[i] = loc[i].lerp(avg, 0.35 if i in hot else 0.18)
            loc = newloc
    for i, p in enumerate(loc):
        me_new.vertices[i].co = inv @ p
    me_new.update()
    for f in me_new.polygons:
        f.use_smooth = True

    # ③ 교체(멱등) — 원본은 숨겨 남긴다
    fit["formcheck_gear"] = 1
    fit["fit_baked"] = 1
    fit["fit_moved"] = moved
    fit["fit_inside"] = inside_n
    src_name = "pro_shorts_src"
    shorts_obj.name = src_name
    shorts_obj.hide_render = True
    shorts_obj.hide_viewport = True
    fit.name = "pro_shorts"
    bpy.context.view_layer.update()
    out = dict(baked=True, moved=int(moved), inside=int(inside_n), offset=offset,
               verts=len(me_new.vertices))
    if verbose:
        print("GEAR_FIT_PASS", json.dumps(out))
    return out


def finalize_gear(char_obj=None, fit=None):
    """렌더 직전 한 줄 — ① 쇼츠를 포즈 몸에 기하 고정 → ② hl 투과 재동기화.

    `FC_GEAR_QC_ONLY=1` 이면 렌더 없이 밀착 수치만 찍고 끝난다(회귀 측정용).
    """
    out = {}
    if not _HAS_BPY:
        return out
    char_obj = char_obj or bpy.data.objects.get("char1")
    do_fit = os.environ.get("FC_GEAR_FIT", "1") == "1"
    try:
        shorts_deform_stack(char_obj)          # 스택을 먼저 정본으로 맞춘다(스킨·순서·Shrink)
    except Exception as _e:
        print("GEAR stack skipped:", _e)
    if do_fit:
        try:
            out["fit_pass"] = fit_shorts_to_body(char_obj)
        except Exception as _e:
            print("GEAR fit_pass skipped:", _e)
    out.update(sync_gear_hl(char_obj))
    if os.environ.get("FC_GEAR_QC_ONLY") == "1":
        r = gear_fit_report(char_obj)
        out["fit"] = r
        print("GEAR_FIT", json.dumps(r, ensure_ascii=False))
        raise SystemExit(0)
    return out


def sync_gear_hl(char_obj, groups=None):
    """장비 전체 hl 동기화 — 렌더 스크립트가 hl 을 채운 직후 한 줄로 부른다(장비 없으면 no-op).

    구워진 쇼츠의 재질도 여기서 **현재 dye/emit 값으로 다시 만든다** — 렌더 스크립트가
    `ensure_gear` 를 부르지 않고 `sync_gear_hl` 만 불러도 톤 파라미터가 반영된다(fc06 처럼
    복장을 따로 다루는 옛 렌더러가 옛 값(0.30/0.35)으로 민트색으로 뜨던 문제).
    """
    out = {}
    if os.environ.get("FC_GEAR_HIDE"):          # 진단용: 특정 장비를 렌더에서 숨긴다
        for nm in os.environ["FC_GEAR_HIDE"].split(","):
            if nm in bpy.data.objects:
                bpy.data.objects[nm].hide_render = True
    if "pro_shorts" in bpy.data.objects:
        _shorts_material()                      # 현재 dye/emit·질감을 구워진 쇼츠에도 반영(멱등)
        out["fit_stack"] = shorts_deform_stack(
            char_obj, offset=_env_float("FC_GEAR_OFFSET", SHORTS_FIT["offset"]),
            dqs=(os.environ.get("FC_GEAR_DQS", "1") == "1"),
            sub=int(_env_float("FC_GEAR_SUB", SHORTS_FIT["sub"])))
        out["pro_shorts"] = sync_shorts_hl(char_obj, bpy.data.objects["pro_shorts"], groups=groups)
        if os.environ.get("FC_GEAR_QC") == "1":
            out["fit"] = gear_fit_report(char_obj)
    return out


# ====================================================================== 비니
def _beanie_knit_material():
    mat = bpy.data.materials.get("pro_beanie_mat")
    if mat:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new("pro_beanie_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = [n for n in nodes if n.type == 'BSDF_PRINCIPLED'][0]
    bsdf.inputs['Base Color'].default_value = (*BEANIE_SPEC["base"], 1.0)
    bsdf.inputs['Roughness'].default_value = BEANIE_SPEC["roughness"]
    bsdf.inputs['Metallic'].default_value = BEANIE_SPEC["metallic"]
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = BEANIE_SPEC["sheen"]
    if 'Sheen Roughness' in bsdf.inputs:
        bsdf.inputs['Sheen Roughness'].default_value = 0.45
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = BEANIE_SPEC["specular"]

    tex = nodes.new("ShaderNodeTexCoord")
    # 니트 직조: 가로/세로 웨이브를 곱해 '코' 모양 격자 + 잡섬유 노이즈
    w1 = nodes.new("ShaderNodeTexWave")
    w1.wave_type = 'BANDS'
    w1.bands_direction = 'X'
    w1.inputs['Scale'].default_value = 6.5
    w1.inputs['Distortion'].default_value = 4.0
    w1.inputs['Detail'].default_value = 2.0
    w2 = nodes.new("ShaderNodeTexWave")
    w2.wave_type = 'BANDS'
    w2.bands_direction = 'Z'
    w2.inputs['Scale'].default_value = 6.5
    w2.inputs['Distortion'].default_value = 4.0
    w2.inputs['Detail'].default_value = 2.0
    links.new(tex.outputs['Object'], w1.inputs['Vector'])
    links.new(tex.outputs['Object'], w2.inputs['Vector'])

    mul = nodes.new("ShaderNodeMath")
    mul.operation = 'MULTIPLY'
    links.new(w1.outputs['Fac'], mul.inputs[0])
    links.new(w2.outputs['Fac'], mul.inputs[1])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs['Scale'].default_value = 26.0
    noise.inputs['Detail'].default_value = 8.0
    noise.inputs['Roughness'].default_value = 0.7
    links.new(tex.outputs['Object'], noise.inputs['Vector'])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = 'FLOAT'
    mix.inputs[0].default_value = 0.35
    links.new(mul.outputs[0], mix.inputs[2])
    links.new(noise.outputs['Fac'], mix.inputs[3])

    bump = nodes.new("ShaderNodeBump")
    bump.inputs['Strength'].default_value = 0.30
    bump.inputs['Distance'].default_value = 0.006
    links.new(mix.outputs[0], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def _label_material(name="pro_beanie_label_mat", base=(0.085, 0.086, 0.090)):
    mat = bpy.data.materials.get(name)
    if mat:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = [n for n in nodes if n.type == 'BSDF_PRINCIPLED'][0]
    bsdf.inputs['Base Color'].default_value = (*base, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.95
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.05
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = 0.25
    tex = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'Z'
    wave.inputs['Scale'].default_value = 14.0
    wave.inputs['Distortion'].default_value = 1.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs['Strength'].default_value = 0.25
    bump.inputs['Distance'].default_value = 0.004
    links.new(tex.outputs['Object'], wave.inputs['Vector'])
    links.new(wave.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def beanie_surface_xyz(theta_deg, z, ring_def, ribs=True):
    """(theta, z) → (x, y, z) cm — Blender 없이도 도는 순수 계산."""
    """(theta, z) → 비니 표면 점 (cm). 접힌 단/크라운 제어점을 z 로 선형 보간.

    ribs=False 면 골지 변위를 뺀 매끈한 타원면 — 라벨 패치처럼 골지 위를 평평하게
    덮는 부품을 붙일 때 쓴다(골지 결을 따라가면 패치 가장자리가 천을 뚫는다).
    """
    zs = [r[0] for r in ring_def]
    if z <= zs[0]:
        a = b = ring_def[0]
        t = 0.0
    elif z >= zs[-1]:
        a = b = ring_def[-1]
        t = 1.0
    else:
        for i in range(len(zs) - 1):
            if zs[i] <= z <= zs[i + 1]:
                a, b = ring_def[i], ring_def[i + 1]
                t = (z - zs[i]) / max(1e-9, zs[i + 1] - zs[i])
                break
    rx = a[1] * (1 - t) + b[1] * t
    ry = a[2] * (1 - t) + b[2] * t
    cy = a[3] * (1 - t) + b[3] * t
    amp = a[4] * (1 - t) + b[4] * t
    d = beanie_radial_offset(theta_deg, z, amp) if ribs else 0.0
    th = math.radians(theta_deg)
    # 단(접힌 반) 아랫단은 뒤통수 쪽으로 살짝 내려온다 — 정수리 뒤 여유와 같은 결
    dip = 0.0
    if z < 172.3:
        w = 1.0 - smoothstep(z, 168.05, 172.3)
        dip = -0.85 * w * max(0.0, math.sin(th)) ** 1.5 + 0.22 * w * max(0.0, -math.sin(th)) ** 2
    return ((rx + d) * math.cos(th), cy + (ry + d) * math.sin(th), z + dip)


def _beanie_surface(theta_deg, z, ring_def, ribs=True):
    """위 순수 계산을 mathutils.Vector 로 감싼다(Blender 전용)."""
    return Vector(beanie_surface_xyz(theta_deg, z, ring_def, ribs=ribs))


def _build_beanie_mesh(segments=BEANIE_SEGMENTS):
    rings = beanie_rings()
    bm = bmesh.new()
    loops = []
    for (z, rx, ry, cy, amp) in rings:
        ring = []
        for i in range(segments):
            theta = 360.0 * i / segments
            ring.append(bm.verts.new(_beanie_surface(theta, z, rings)))
        loops.append(ring)
    for r in range(len(loops) - 1):
        p0, p1 = loops[r], loops[r + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((p0[i], p0[ni], p1[ni], p1[i]))
    # 꼭대기 — 6패널이 한 점으로 모인다
    apex = bm.verts.new(Vector((0.0, rings[-1][3] + 0.01, BEANIE_APEX_Z)))
    top = loops[-1]
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((top[i], top[ni], apex))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("pro_beanie_me")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def _bind_head(obj, arm, char_obj):
    obj.parent = arm
    obj.matrix_parent_inverse = char_obj.matrix_parent_inverse.copy()
    vg = obj.vertex_groups.new(name="Head")
    vg.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    m = obj.modifiers.new("Armature", 'ARMATURE')
    m.object = arm


def _label_point(theta_c, half_deg, z0, z1, tx, tz, offset, rings):
    th = theta_c + (tx - 0.5) * 2.0 * half_deg
    z = z0 * (1 - tz) + z1 * tz
    p = _beanie_surface(th, z, rings, ribs=False)
    th_r = math.radians(th)
    return Vector((p.x + math.cos(th_r) * offset, p.y + math.sin(th_r) * offset, p.z))


def _build_label(theta_c=-46.0, z0=169.34, z1=170.22, half_deg=3.8, offset=0.085,
                 rows=11, cols=13):
    """접힌 단 앞 왼쪽(관자놀이 위) 미니멀 직조 라벨 패치 + 스티치 테두리.
    반환: (패치 메시, 스티치 메시)
    """
    rings = beanie_rings()
    bm = bmesh.new()
    grid = []
    for j in range(rows):
        tz = j / (rows - 1)
        row = [bm.verts.new(_label_point(theta_c, half_deg, z0, z1, i / (cols - 1), tz, offset, rings))
               for i in range(cols)]
        grid.append(row)
    for j in range(rows - 1):
        for i in range(cols - 1):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    patch_me = bpy.data.meshes.new("pro_beanie_label_me")
    bm.to_mesh(patch_me)
    bm.free()
    for p in patch_me.polygons:
        p.use_smooth = True

    # 스티치 테두리 — 패치 안쪽 0.10~0.19 지점을 가는 띠 4개(아래·위·좌·우)로 돈다
    bm = bmesh.new()
    M = 6

    def ribbon(p0, p1, q0, q1, n=M):
        va, vb = [], []
        for k in range(n + 1):
            t = k / n
            ax = p0[0] * (1 - t) + p1[0] * t
            az = p0[1] * (1 - t) + p1[1] * t
            bx = q0[0] * (1 - t) + q1[0] * t
            bz = q0[1] * (1 - t) + q1[1] * t
            va.append(bm.verts.new(_label_point(theta_c, half_deg, z0, z1, ax, az, offset + 0.024, rings)))
            vb.append(bm.verts.new(_label_point(theta_c, half_deg, z0, z1, bx, bz, offset + 0.024, rings)))
        for k in range(n):
            bm.faces.new((va[k], va[k + 1], vb[k + 1], vb[k]))

    ribbon((0.10, 0.13), (0.90, 0.13), (0.10, 0.20), (0.90, 0.20))   # 아래
    ribbon((0.10, 0.80), (0.90, 0.80), (0.10, 0.87), (0.90, 0.87))   # 위
    ribbon((0.10, 0.13), (0.13, 0.80), (0.17, 0.13), (0.20, 0.80))   # 왼쪽
    ribbon((0.87, 0.13), (0.90, 0.80), (0.80, 0.13), (0.83, 0.80))   # 오른쪽
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    stitch_me = bpy.data.meshes.new("pro_beanie_stitch_me")
    bm.to_mesh(stitch_me)
    bm.free()
    return patch_me, stitch_me


def apply_beanie(arm, char_obj, rebuild=False):
    """힙한 핏 차콜 숏 비니 — 48골지 접힌 단 + 6패널 다트 크라운 + 라벨 패치."""
    if "pro_beanie" in bpy.data.objects and not rebuild:
        return bpy.data.objects["pro_beanie"]

    for name in ("pro_beanie", "pro_beanie_label", "pro_beanie_stitch"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    patch_me, stitch_me = _build_label()
    beanie = bpy.data.objects.new("pro_beanie", _build_beanie_mesh())
    bpy.context.collection.objects.link(beanie)
    _bind_head(beanie, arm, char_obj)
    sol_b = beanie.modifiers.new("Solidify", 'SOLIDIFY')
    sol_b.thickness = 0.12
    sol_b.offset = -1.0
    sol_b.use_rim = True
    sub = beanie.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 1
    sub.render_levels = 1
    beanie.data.materials.append(_beanie_knit_material())

    label = bpy.data.objects.new("pro_beanie_label", patch_me)
    bpy.context.collection.objects.link(label)
    _bind_head(label, arm, char_obj)
    sol = label.modifiers.new("Solidify", 'SOLIDIFY')
    sol.thickness = 0.015
    sol.offset = 1.0
    label.data.materials.append(_label_material())

    stitch = bpy.data.objects.new("pro_beanie_stitch", stitch_me)
    bpy.context.collection.objects.link(stitch)
    _bind_head(stitch, arm, char_obj)
    stitch.data.materials.append(
        _label_material(name="pro_beanie_stitch_mat", base=(0.13, 0.13, 0.135)))
    return _tag(beanie)


# ====================================================================== 진입점
def ensure_gear(char_obj=None, arm=None, rebuild=False, cfg=None):
    """공용 진입점 — 장비를 '있으면 쓰고 없으면 만든다'(멱등). 새 종목 스크립트의 한 줄.

        import mannequin_gear as MG
        gear = MG.ensure_gear(mesh, arm)      # 블렌드에 구워져 있으면 즉시 반환
        ... 포즈/카메라/렌더 ...
        MG.sync_gear_hl(mesh)                 # hl 채운 뒤
    """
    cfg = dict(PRESET, **(cfg or {}))
    char_obj = char_obj or bpy.data.objects.get("char1")
    if arm is None:
        arm = bpy.data.objects.get("Armature")
    out = {}
    head_body_material()          # 민무늬 두부용 바디 재질(노멀맵 없는 clay_head) 보장
    if "pro_shorts" in bpy.data.objects:
        _shorts_material()        # 구워진 쇼츠에도 현재 dye/emit 값을 반영(멱등·노드만 재구성)
    out["faceless_head"] = apply_faceless_head(char_obj, arm, cfg)
    out["pro_shorts"] = apply_pro_shorts(char_obj, waist_z=cfg["waist_z"],
                                         thigh_z=cfg["thigh_z"], rebuild=rebuild, cfg=cfg)
    out["pro_beanie"] = apply_beanie(arm, char_obj, rebuild=rebuild)
    return out


def gear_report():
    """현재 씬의 장비 상태(검증/로그용)."""
    rep = {}
    for name in GEAR_OBJECTS:
        o = bpy.data.objects.get(name)
        if o is None:
            rep[name] = None
            continue
        rep[name] = dict(verts=len(o.data.vertices),
                         mats=[m.name for m in o.data.materials],
                         mods=[(m.name, m.type) for m in o.modifiers])
    return rep
