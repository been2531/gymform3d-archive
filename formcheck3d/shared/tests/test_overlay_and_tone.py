"""화면 규칙 테스트 — ① 몸 위 척추선 금지(overlay_policy) ② 매트 그레이 바디 톤(body_material).

    python3 -m pytest work/avsb/shared/tests -q

03 rev.1 반려 사유 두 가지(몸 위 척추선 / 석고 흰색 바디)가 코드로 되돌아오지 않게 고정한다.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import body_material as BM  # noqa: E402
import overlay_policy as OV  # noqa: E402


# ---------------------------------------------------------------- overlay_policy
def test_body_layers_off_for_deliverable_profiles():
    for name in ("card", "sheet", "render"):
        cfg = OV.profile(name)
        assert OV.body_layers(cfg) == [], f"{name}: 몸 위 레이어가 켜져 있다 {OV.body_layers(cfg)}"


def test_sheet_keeps_only_floor_datums():
    cfg = OV.profile("sheet")
    assert cfg["floor"] and cfg["support"] and cfg["com_drop"] and cfg["bar_datum"]
    assert not cfg["spine_curve"] and not cfg["spine_nodes"] and not cfg["spine_chord"]


def test_card_has_no_annotations_at_all():
    cfg = OV.profile("card")
    assert [k for k in OV.ALL_LAYERS if cfg[k]] == []


def test_diagnostic_has_everything():
    cfg = OV.profile("diagnostic")
    assert all(cfg[k] for k in OV.ALL_LAYERS)


def test_check_rejects_drawn_body_layer():
    cfg = OV.profile("sheet")
    OV.check(cfg)                       # 아무것도 안 그렸으면 통과
    with pytest.raises(OV.OverlayPolicyError):
        OV.check(cfg, drawn={"spine_curve", "floor"})
    with pytest.raises(OV.OverlayPolicyError):
        OV.check(OV.profile("diagnostic"))   # 프로파일 자체가 금지 레이어를 켠 경우


def test_assert_clean_blocks_custom_body_layer():
    OV.assert_clean(floor=True)
    with pytest.raises(OV.OverlayPolicyError):
        OV.assert_clean(spine_nodes=True)


def test_unknown_profile_and_describe():
    with pytest.raises(KeyError):
        OV.profile("nope")
    s = OV.describe(OV.profile("sheet"))
    assert "spine_curve" in s and s.startswith("overlay[sheet]")


def test_manifest_form():
    m = OV.as_manifest(OV.profile("card"))
    assert m["profile"] == "card" and m["body_layers"] == [] and m["enabled"] == []


# ---------------------------------------------------------------- body_material
def test_default_is_matte_gray():
    cfg = BM.resolve(BM.DEFAULT)
    assert cfg["preset"] == "matte_gray"
    assert BM.is_matte(cfg)


def test_clay_white_is_not_matte():
    assert not BM.is_matte(BM.resolve("clay_white"))


@pytest.mark.parametrize("name", ["matte_gray", "matte_graphite"])
def test_matte_presets_keep_glow_untouched(name):
    cfg = BM.resolve(name)
    assert cfg["glow"] == 1.0                      # 발광 경로는 건드리지 않는다
    assert max(cfg["base"]) <= BM.WHITE_MAX        # 흰 마네킹 금지
    assert cfg["roughness"] >= BM.MATTE_ROUGH_MIN  # 매트
    assert cfg["specular"] <= BM.MATTE_SPEC_MAX    # 석고 하이라이트 금지
    assert cfg["light_scale"] <= BM.LIGHT_SCALE_MAX


def test_matte_gray_is_darker_than_clay_white():
    g = BM.resolve("matte_gray")
    c = BM.resolve("clay_white")
    assert sum(g["base"]) < 0.6 * sum(c["base"])
    assert g["light_scale"] < c["light_scale"]


def test_unknown_preset_and_override():
    with pytest.raises(KeyError):
        BM.resolve("nope")
    cfg = BM.resolve("matte_gray", roughness=0.7)
    assert cfg["roughness"] == 0.7 and cfg["preset"] == "matte_gray"


def test_describe_mentions_light_scale():
    s = BM.describe(BM.resolve("matte_gray"))
    assert "light×0.85" in s and s.startswith("body_tone[matte_gray]")
