"""body_material — 해부 마네킹 바디 톤의 공용 프리셋 (01~14 공통).

## 왜 (2026-12-01 사용자 지시)

rev.1 마네킹은 base color 0.60 선형(≈ sRGB 0.8) + roughness 0.44 라 화면에서 **석고 흰색**으로 뜨고,
키 라이트(560 W)에 물리면 거의 순백이 된다. 그러면 ① 근육 사이 음영이 날아가 형태가 뭉개지고,
② 배경(#0e0f13)과의 대비가 '하얀 덩어리'로만 남고, ③ 빨강/초록 발광이 상대적으로 죽는다.
레퍼런스(3D 해부 계정)는 **차분한 매트 그레이 몸체 + 어두운 배경 + 강한 발광** 조합이다.

## 프리셋

- `clay_white`     — rev.1 원본(0.60 / rough 0.44 / spec 0.35 / light×1.0). 되돌릴 때 쓴다.
- `matte_gray`     — **기본값**. rev.2(2026-12-03 상위 계정 톤 정렬): 선형 base 0.265 ·
  roughness 0.845 · spec 0.09 · light×0.85. rev.1(0.20 / 0.64 / 0.22)은 `matte_gray_v1` 로 보존.
- `matte_gray_v1`  — 2026-12-02 값. 되돌릴 때 쓴다.
- `matte_graphite` — 진단용 더 어두운 안(0.15 / 0.66 / 0.20 / light×0.70).

### rev.2 에서 바꾼 것과 근거 (2026-12-03)

상위 3D 해부 계정(@fitprotocol__ 등)의 마네킹은 **무광 미디엄-라이트 그레이**다. rev.1 은
rough 0.64 · spec 0.22 라 정수리·어깨·허벅지에 넓은 하이라이트가 앉아 '광택 나는 플라스틱'
으로 읽혔고, roughness 를 올리면서 base 를 조금 밝혀 회색이 어둡게 죽지 않게 했다.
실측(`shared/_diag/tone_probe.py` + `tone_stats.py`, 760²·24 samples, 스튜디오 조명):

| | 두부 중앙값 sRGB | 흉부 중앙값 sRGB | 차 |
|---|---|---|---|
| rev.1 (0.20 / 0.64 / 0.22) | 0.604 | 0.648 | **−11.2/255** (두부가 어둡다) |
| rev.2 (0.265 / 0.845 / 0.09) | 0.643 | 0.670 | **−7.0/255** (줄무늬 소멸, 차이 4/255 개선) |

두부가 어두웠던 원인은 재질이 아니라 **두부에 걸린 바디 노멀맵**(`tex_0_rig_normal`)이었다 —
민무늬 두부(Head - Planar)의 UV 에 몸통 근육 노멀이 얹혀 목·턱에 줄무늬 음영이 생겼다.
`mannequin_gear.head_body_material()` 이 노멀맵을 뺀 `clay_head` 를 만들어 두부에만 쓰고,
이 모듈이 `clay`·`clay_head` 를 같은 값으로 칠한다(2026-12-03).

base color 만 낮추면 AgX 뷰트랜스폼의 롤오프에 눌려 '회색으로 칠한 흰 마네킹'이 된다.
그래서 라이트 에너지도 함께 낮춘다(`light_scale`). 발광(hl)은 라이트와 무관하므로
몸이 차분해질수록 **빨강/초록 발광의 상대 대비가 올라간다**.

값은 렌더 실측으로 잡았다(`_tone/` 비교 시트, 1000×760·16 samples): 몸통 중앙값 sRGB ≈ 0.61,
상위 10% ≈ 0.71, 하위 10% ≈ 0.07 — 근육 경계는 남고 흰 덩어리는 사라지는 구간.

## 하는 일 (재질 노드)

`clay` 재질의 그래프는 `RGB.004(베이스) + HL_TINT_BASE(hl 색)` → `HL_BASE` → Principled Base Color,
그리고 `HL_TINT_EMIT` → Emission(가산). 이 모듈은 **베이스 RGB 노드와 Principled 표면 파라미터**,
그리고 씬 AREA 라이트 에너지만 바꾸고, hl(빨강/초록) 발광 경로는 **건드리지 않는다**.

## 사용 (렌더 스크립트)

    import body_material as BM
    BM.apply(preset=os.environ.get("BODY_TONE", BM.DEFAULT))   # 바디 메쉬 전체 + 라이트

`apply()` 는 bpy 가 있는 환경(Blender)에서만 부른다. 프리셋 데이터는 bpy 없이 읽을 수 있어
`pytest` 가 값 규칙(어둡기·거칠기·발광 불변)을 검사한다.
"""
from __future__ import annotations

# ---------------------------------------------------------------- 프리셋 (bpy 불필요)
# base: 선형 RGB(0~1) · roughness/specular/metallic: Principled BSDF
# light_scale: 씬 AREA 라이트 에너지 배율
# glow: hl 발광 배율 (1.0 = 원본 유지 — 발광 경로는 바꾸지 않는다)
PRESETS = {
    "clay_white": dict(base=(0.600, 0.600, 0.620), roughness=0.44, specular=0.35,
                       metallic=0.0, glow=1.0, light_scale=1.0,
                       note="rev.1 원본 — 석고 흰색(대비 낮음)"),
    "matte_gray": dict(base=(0.265, 0.269, 0.281), roughness=0.845, specular=0.09,
                       metallic=0.0, glow=1.0, light_scale=0.85,
                       note="기본(rev.2) — 무광 미디엄-라이트 그레이(흉부 중앙값 sRGB 0.65), 넓은 하이라이트 제거"),
    "matte_gray_v1": dict(base=(0.200, 0.203, 0.212), roughness=0.64, specular=0.22,
                          metallic=0.0, glow=1.0, light_scale=0.85,
                          note="rev.1(2026-12-02) — 광택이 남아 '젖은 플라스틱'으로 읽히던 값"),
    "matte_graphite": dict(base=(0.150, 0.153, 0.162), roughness=0.66, specular=0.20,
                           metallic=0.0, glow=1.0, light_scale=0.70,
                           note="진단용 — 더 어두운 안(발광만 남겨 확인)"),
}
DEFAULT = "matte_gray"

# 바디 재질 이름 — 이 재질을 쓰는 오브젝트만 바디 톤 대상이다(복장 재질은 제외).
BODY_MATERIALS = ("clay", "clay_head")
# GEAR_TAG 이 붙어 있지만 몸인 오브젝트(민무늬 두부) — 바디 톤을 반드시 같이 칠한다.
BODY_GEAR_OBJECTS = ("faceless_head",)

# 이 성질은 프리셋이 지켜야 한다(테스트가 검사)
MATTE_ROUGH_MIN = 0.55     # 매트: 거칠기 하한(광택·젖은 플라스틱 금지)
MATTE_SPEC_MAX = 0.30      # 스페큘러 상한(석고 하이라이트 금지)
MATTE_ROUGH_TARGET = (0.78, 0.88)   # 2026-12-03 상위 계정 기준(무광) — 기본 프리셋이 이 구간
WHITE_MAX = 0.50           # base 각 채널 상한 — 이보다 밝으면 '흰 마네킹'
LIGHT_SCALE_MAX = 1.0      # 원본보다 밝히지 않는다


def resolve(preset=DEFAULT, **overrides):
    """프리셋 이름(+덮어쓸 값) → 설정 dict."""
    if preset not in PRESETS:
        raise KeyError(f"unknown body tone preset {preset!r} (have {sorted(PRESETS)})")
    cfg = dict(PRESETS[preset])
    cfg.update(overrides)
    cfg["preset"] = preset
    return cfg


def is_matte(cfg):
    """매트 그레이 조건(어둡고·거칠고·광택 낮음)을 만족하는가."""
    base = cfg["base"]
    return (max(base) <= WHITE_MAX and cfg["roughness"] >= MATTE_ROUGH_MIN
            and cfg["specular"] <= MATTE_SPEC_MAX and cfg["metallic"] == 0.0
            and cfg.get("light_scale", 1.0) <= LIGHT_SCALE_MAX)


def describe(cfg):
    b = cfg["base"]
    return (f"body_tone[{cfg['preset']}] base=({b[0]:.3f},{b[1]:.3f},{b[2]:.3f}) "
            f"rough={cfg['roughness']:.2f} spec={cfg['specular']:.2f} "
            f"light×{cfg.get('light_scale', 1.0):.2f} glow×{cfg['glow']:.2f}")


# ---------------------------------------------------------------- Blender 적용
def _find_base_rgb(bsdf):
    """Principled Base Color 로 들어오는 그래프에서 '단색 베이스' RGB 노드를 찾는다.

    clay 그래프: HL_BASE(MIX) Color1 ← RGB.004. 링크가 없으면 None(=직접 base color).
    """
    sock = bsdf.inputs["Base Color"]
    if not sock.is_linked:
        return None
    node = sock.links[0].from_node
    seen = set()
    while node is not None and node.name not in seen:
        seen.add(node.name)
        if node.type == "RGB":
            return node
        nxt = None
        for inp in node.inputs:
            if inp.name in ("Color1", "Color", "A") and inp.is_linked:
                nxt = inp.links[0].from_node
                break
        node = nxt
    return None


def is_body_object(o, bpy=None):
    """바디 톤을 칠할 오브젝트인가 — 몸 재질(clay/clay_head)을 쓰는 메쉬만 True.

    복장(비니·라벨·스티치·쇼츠)은 재질이 `pro_*` 라 False 다. 2026-12-03 이전 판은
    `formcheck_gear` 태그만 봐서, 태그가 없는 비니 라벨/스티치를 바디 그레이로 칠해버렸다
    (비니에 회색 사각 패치가 남던 원인).
    """
    if o is None or o.type != "MESH":
        return False
    if o.name in BODY_GEAR_OBJECTS:
        return True
    if o.get("formcheck_gear"):
        return False
    return any(s.material is not None and s.material.name in BODY_MATERIALS
               for s in o.material_slots)


def apply(preset=DEFAULT, obj=None, bpy=None, **overrides):
    """바디 메쉬 재질 + 씬 라이트에 프리셋을 적용하고 적용 내역을 돌려준다 (Blender 전용)."""
    if bpy is None:
        import bpy as _bpy  # noqa: F401  (Blender 안에서만)
        bpy = _bpy
    cfg = resolve(preset, **overrides)
    # 공용 복장(mannequin_gear)은 바디 톤 대상이 아니다 — 재질·시인(Sheen)을 덮어쓰지 않는다.
    targets = ([obj] if obj is not None
               else [o for o in bpy.data.objects if is_body_object(o, bpy)])
    done = []
    for o in targets:
        for slot in o.material_slots:
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            rgb = _find_base_rgb(bsdf)
            if rgb is not None:
                rgb.outputs[0].default_value = (*cfg["base"], 1.0)
            else:
                bsdf.inputs["Base Color"].default_value = (*cfg["base"], 1.0)
            bsdf.inputs["Roughness"].default_value = cfg["roughness"]
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = cfg["specular"]
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = cfg["metallic"]
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.0
            # hl 발광 경로(HL_TINT_EMIT / HL_EMIT / Emission)는 그대로 둔다
            done.append({"object": o.name, "material": m.name,
                         "base_node": rgb.name if rgb is not None else "BSDF",
                         "base": cfg["base"], "roughness": cfg["roughness"],
                         "specular": cfg["specular"]})
    lights = []
    scale = cfg.get("light_scale", 1.0)
    if scale != 1.0:
        for o in bpy.data.objects:
            if o.type != "LIGHT":
                continue
            o.data.energy = o.data.energy * scale
            lights.append({"light": o.name, "energy": round(o.data.energy, 1)})
    return {"preset": cfg["preset"], "cfg": cfg, "applied": done, "lights": lights}


def current(bpy=None):
    """현재 재질의 base/roughness/specular 를 읽는다 (확인용)."""
    if bpy is None:
        import bpy
    out = []
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        rgb = _find_base_rgb(bsdf)
        base = tuple(round(x, 3) for x in (rgb.outputs[0].default_value[:3] if rgb is not None
                                           else bsdf.inputs["Base Color"].default_value[:3]))
        out.append({"material": m.name, "base": base,
                    "roughness": round(bsdf.inputs["Roughness"].default_value, 3),
                    "specular": round(bsdf.inputs["Specular IOR Level"].default_value, 3),
                    "base_node": rgb.name if rgb is not None else "BSDF"})
    return out


# ================================================================ 근육 다중 색상 코딩
# 2026-12-02 사용자 지시(상위 계정 보완 3번): 매트 그레이 바디 위에
#   주동근(Main)    = 1번 채널(R)  — 종목의 주 표적
#   보조근/코어(Synergist/Stabilizer) = 2번 채널(G)
#   힘줄/관절(Tendon) = 3번 채널(B)
# 을 2~3색 발광+음영으로 구분한다. hl 컬러 속성의 R/G/B 를 그대로 채널로 쓴다
# (기존 Grab3D 리그의 hl 규약과 동일 — R=빨강, G=초록. 3번째 B 는 이번에 추가).
CODING = dict(
    main=dict(emit=(1.00, 0.16, 0.10), tint=(0.55, 0.10, 0.08), gain=1.35),     # 주동근 — 적색
    syn=dict(emit=(0.20, 1.00, 0.45), tint=(0.10, 0.42, 0.20), gain=1.05),      # 보조근 — 초록
    tendon=dict(emit=(1.00, 0.62, 0.16), tint=(0.42, 0.26, 0.08), gain=0.80),   # 힘줄 — 호박
)
TINT_MIX = 0.34        # 베이스 컬러에 섞는 색 비율(발광만으로는 '색칠한 마네킹'이 된다)
EMIT_TOTAL = 1.0       # 발광 세기(프리셋 glow 배율과 곱해진다)


def coding_channels():
    """(채널 이름, 발광색, 틴트색, 게인) 목록 — 테스트·문서용."""
    return [(k, v["emit"], v["tint"], v["gain"]) for k, v in CODING.items()]


def coding_material(name="body_coding", preset=DEFAULT, bpy=None, **overrides):
    """근육 코딩 셰이더를 만들고 오브젝트에 붙일 수 있는 재질을 돌려준다 (Blender 전용).

    노드 그래프
      Attribute("hl") → SeparateColor
        R → Math(gain_main)  → CombineColor(R) ┐
        G → Math(gain_syn)   → CombineColor(G) ├→ Emission Color, Emission Strength=EMIT_TOTAL*glow
        B → Math(gain_tendon)→ CombineColor(B) ┘
      Base Color = Mix(mat_gray_base, coded_tint, TINT_MIX)
    발광은 채널이 0 인 곳에서 0 이므로 몸통은 매트 그레이 그대로 남는다.
    """
    if bpy is None:
        import bpy as _bpy
        bpy = _bpy
    cfg = resolve(preset, **overrides)
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (380, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = cfg["roughness"]
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = cfg["specular"]
    bsdf.inputs["Metallic"].default_value = cfg["metallic"]
    for nm, val in (("Sheen Weight", 0.0), ("Coat Weight", 0.0)):
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = val

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "hl"
    attr.attribute_type = "GEOMETRY"
    attr.location = (-700, 0)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-500, 0)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # 채널별 **발광색 × 게인 × 세기** 를 더한다:
    #   emission = R*(적색) + G*(초록) + B*(호박)
    # (채널을 그대로 RGB 성분으로 쓰면 B=힘줄이 파랗게 나온다 — 실측으로 확인하고 고침)
    acc = None
    for i, key in enumerate(("main", "syn", "tendon")):
        col = nt.nodes.new("ShaderNodeRGB")
        col.name = f"CODING_{key.upper()}_COLOR"
        col.outputs[0].default_value = (*CODING[key]["emit"], 1.0)
        col.location = (-520, -220 - 100 * i)
        gain = nt.nodes.new("ShaderNodeMath")
        gain.name = f"CODING_{key.upper()}_GAIN"
        gain.operation = "MULTIPLY"
        gain.inputs[1].default_value = CODING[key]["gain"] * EMIT_TOTAL * float(cfg.get("glow", 1.0))
        gain.location = (-320, 120 - 120 * i)
        nt.links.new(sep.outputs[i], gain.inputs[0])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        mul.location = (-160, 120 - 120 * i)
        nt.links.new(col.outputs[0], mul.inputs["A"])
        nt.links.new(gain.outputs[0], mul.inputs["B"])
        if acc is None:
            acc = mul
        else:
            add = nt.nodes.new("ShaderNodeMix")
            add.data_type = "RGBA"
            add.blend_type = "ADD"
            add.inputs["Factor"].default_value = 1.0
            add.location = (-20, 60 - 120 * i)
            nt.links.new(acc.outputs["Result"], add.inputs["A"])
            nt.links.new(mul.outputs["Result"], add.inputs["B"])
            acc = add
    nt.links.new(acc.outputs["Result"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0

    # 베이스: 매트 그레이 + 코딩 틴트(발광이 닿는 곳만 색이 산다)
    tint = nt.nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MIX"
    tint.location = (-120, -320)
    tint.inputs["Factor"].default_value = TINT_MIX
    tint.inputs["A"].default_value = (*cfg["base"], 1.0)
    nt.links.new(acc.outputs["Result"], tint.inputs["B"])
    nt.links.new(tint.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def apply_coding(obj, preset=DEFAULT, name="body_coding", bpy=None, **overrides):
    """오브젝트의 모든 재질을 코딩 셰이더 하나로 교체한다."""
    mat = coding_material(name=name, preset=preset, bpy=bpy, **overrides)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat
