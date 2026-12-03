"""overlay_policy — 화면 위에 얹는 주석 레이어의 공용 허용 규칙 (03~14 공통).

## 왜 만들었나 (03 rev.1 실패)

카드와 검수 시트의 **몸통 위에 척추 관절선(실선)·관절 노드·중립 기준 점선(현)** 을 겹쳐 그렸다.
3D 해부 메쉬의 요추·둔근 발광과 척추 실루엣만으로도 A(허리 말림) vs B(중립 척추)가
이미 구분되는데, 몸 위에 선을 얹으니 실루엣이 끊기고 화면이 지저분해졌다.
→ **몸 위 선은 기본값이 '없음'** 이다. 필요하면 명시적으로 켠다(진단용 프로파일).

## 규칙

- `BODY_LAYERS` — 몸(메쉬 실루엣) 위에 그리는 레이어. 발표 산출물(카드·시트)에서는 **전부 OFF**.
- 바닥에 닿는 기준선(`floor`·`support`·`com_drop`·`bar_datum`)은 바닥 기준 주석이라 허용하되,
  카드에서는 쓰지 않는다(카드는 발광·실루엣·캡션만).
- 수치를 꼭 보여야 하면 몸 위가 아니라 **패널 모서리 칩**(`corner_notes`)으로 뺀다.
- `diagnostic` 프로파일은 내부 원인 분석용이고 **납품 산출물이 아니다**.

## 사용

    import overlay_policy as OV

    cfg = OV.profile("card")          # 카드: 몸 위 레이어 0
    cfg = OV.profile("sheet")         # 검수 시트: 바닥·지지면·CoM 수직선만
    cfg = OV.profile("diagnostic")    # 내부 진단(발표용 아님)

    if cfg["spine_curve"]:
        draw_spine_curve(...)
    OV.check(cfg, drawn={"spine_curve", "spine_nodes"})   # 금지 레이어를 그렸으면 예외

    OV.describe(cfg)   # 매니페스트/README 에 남길 한 줄 요약
"""
from __future__ import annotations

# ---------------------------------------------------------------- 레이어 정의
# 몸 위에 그리는 레이어 — 카드·시트에서 금지
BODY_LAYERS = ("spine_curve", "spine_nodes", "spine_chord", "spine_label")
# 바닥 기준 주석 — 허용(카드에서는 미사용)
DATUM_LAYERS = ("floor", "support", "com_drop", "com_marker", "bar_datum",
                 "pad_datum", "contact_marks")
# 몸 밖(패널 모서리·여백) 주석 — 허용
MARGIN_LAYERS = ("corner_notes",)

ALL_LAYERS = BODY_LAYERS + DATUM_LAYERS + MARGIN_LAYERS

_DEFAULTS = {
    # 몸 위 — 기본 OFF
    "spine_curve": False,   # 힙→요추→흉추 관절 폴리라인(실선)
    "spine_nodes": False,   # 관절 점
    "spine_chord": False,   # 중립 기준 직선(점선 현)
    "spine_label": False,   # 몸 위에 붙는 라벨 칩
    # 바닥 기준 — 기본 OFF, 시트에서 켠다
    "floor": False,
    "support": False,
    "com_drop": False,
    "com_marker": False,
    "bar_datum": False,
    "pad_datum": False,       # 벤치 패드 상면(z=450) 수평 기준선
    "contact_marks": False,   # 5점 접지 지점 표시(패드·바닥 위, 몸 위 아님)
    # 여백
    "corner_notes": False,
}

# 프로파일 = 기본값 위에 덮어쓸 레이어
_PROFILES = {
    # 완성 카드(1080×1920) — 발광·실루엣·캡션만. 주석 0.
    "card": {},
    # 검수 시트의 메인 샷 — 몸 위 선 없음, 바닥·지지면·합성 CoM·바 기준선만.
    "sheet": {"floor": True, "support": True, "com_drop": True, "com_marker": True,
              "bar_datum": True, "pad_datum": True, "contact_marks": True, "corner_notes": True},
    # 렌더 단계(BLEND/PNG 굽기) — 렌더는 주석을 굽지 않는다.
    "render": {},
    # 내부 진단 — 원인 볼 때만. 납품 금지.
    "diagnostic": {k: True for k in ALL_LAYERS},
}


class OverlayPolicyError(AssertionError):
    """발표 산출물에 금지 레이어(몸 위 선)가 올라갔을 때."""


def profile(name):
    """프로파일 이름 → 레이어 설정 dict (복사본)."""
    if name not in _PROFILES:
        raise KeyError(f"unknown overlay profile {name!r} (have {sorted(_PROFILES)})")
    cfg = dict(_DEFAULTS)
    cfg.update(_PROFILES[name])
    cfg["_profile"] = name
    return cfg


def defaults():
    return dict(_DEFAULTS)


def body_layers(cfg):
    """켜져 있는 몸 위 레이어 목록."""
    return [k for k in BODY_LAYERS if cfg.get(k)]


def check(cfg, drawn=None):
    """금지 레이어가 켜져 있거나 실제로 그려졌으면 OverlayPolicyError.

    drawn: 이번 합성에서 실제로 그린 레이어 이름들(없으면 cfg 만 검사).
    """
    bad = set(body_layers(cfg))
    if drawn:
        bad |= {d for d in drawn if d in BODY_LAYERS}
    if bad:
        raise OverlayPolicyError(
            "몸 위 주석 레이어가 발표 산출물에 올라갔다: " + ", ".join(sorted(bad))
            + " — 프로파일은 card/sheet(몸 위 선 0)를 쓰고, 수치는 corner_notes 로 뺀다.")


def assert_clean(**cfg_overrides):
    """cfg 를 직접 만들 때 쓰는 검사기 — 몸 위 레이어가 하나라도 True 면 예외."""
    cfg = dict(_DEFAULTS)
    cfg.update(cfg_overrides)
    check(cfg)
    return cfg


def describe(cfg):
    """매니페스트·README 한 줄 요약."""
    on = [k for k in ALL_LAYERS if cfg.get(k)]
    off = [k for k in ALL_LAYERS if not cfg.get(k)]
    return (f"overlay[{cfg.get('_profile', 'custom')}] on={','.join(on) or '-'} "
            f"off={','.join(off) or '-'}")


def as_manifest(cfg):
    """JSON 에 넣기 좋은 형태."""
    return {"profile": cfg.get("_profile", "custom"),
            "enabled": [k for k in ALL_LAYERS if cfg.get(k)],
            "body_layers": body_layers(cfg)}
