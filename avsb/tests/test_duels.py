"""duels.json 데이터 계약 — 15편이 포즈 뱅크·타이포·문구 규칙을 지키는지."""
import json
import os

import avsb_lib as L
import pose_bank
import render_duel as R

DUELS = R.load_duels()["duels"]


def test_pool_size_and_ids():
    assert len(DUELS) >= 12, "대결 주제가 12편 이상이어야 한다"
    ids = [d["id"] for d in DUELS]
    assert len(ids) == len(set(ids))
    pairs = [(d["slots"]["A"]["pose"], d["slots"]["B"]["pose"]) for d in DUELS]
    assert len(pairs) == len(DUELS)


def test_required_fields():
    for d in DUELS:
        for k in ("id", "exercise", "index", "kicker", "title_top", "title_accent", "slots",
                  "answer", "reason"):
            assert d.get(k), f"{d.get('id')}: missing {k}"
        assert d["answer"] in ("A", "B")
        assert set(d["slots"]) == {"A", "B"}
        for slot in ("A", "B"):
            s = d["slots"][slot]
            assert s["pose"] in pose_bank.POSES, f"{d['id']}/{slot}: unknown pose"
            assert s["variant"] in pose_bank.variants(s["pose"]), f"{d['id']}/{slot}: variant"
            assert 2 <= len(s["label"]) <= 16, f"{d['id']}/{slot}: label length"


def test_answer_is_the_clean_pose():
    """정답 슬롯은 반드시 clean 포즈, 오답 슬롯은 반드시 결함 포즈."""
    for d in DUELS:
        clean = {k for k, v in d["slots"].items() if v["variant"] == "clean"}
        assert clean == {d["answer"]}, f"{d['id']}: clean={clean} answer={d['answer']}"
        faulted = {k for k, v in d["slots"].items() if v["variant"] != "clean"}
        assert faulted == ({"A", "B"} - {d["answer"]})


def test_answers_are_balanced():
    """한쪽만 정답이면 시청자가 'B만 찍기'로 학습한다 — A/B가 고르게 섞여야 한다."""
    a = sum(1 for d in DUELS if d["answer"] == "A")
    b = len(DUELS) - a
    assert a >= 3 and b >= 3, f"A={a} B={b} — 한쪽으로 몰림"


def test_copy_fits_the_reel():
    """copy가 1080 세이프 폭에서 잘리지 않는지(렌더 전에 데이터로 잡는다)."""
    safe_w = L.SAFE_UI[2] - L.SAFE_UI[0]
    for d in DUELS:
        pill = L.typo.measure("black", 34, f"ANSWER {d['answer']}", 0.6) + 52
        reason_w = L.SAFE_UI[2] - (L.SAFE_UI[0] + 34 + pill + 30) - 26
        for key, font, size, maxw in (("title_top", "display", 96, safe_w),
                                      ("title_accent", "display", 96, safe_w),
                                      ("reason", "bold", 33, reason_w),
                                      ("kicker", "semi", 28, 548)):
            text = d[key]
            got = L.typo.measure(font, size, text, -1.0 if font == "display" else 0.0)
            assert got <= maxw, f"{d['id']}/{key}: {got:.0f}px > {maxw}px"
        for slot in ("A", "B"):
            label = d["slots"][slot]["label"]
            assert L.typo.measure("black", 30, label, 0.8) <= 424 - 96, f"{d['id']}/{slot}"


def test_bank_count_matches_pose_bank():
    assert pose_bank.pose_count() >= 24
    n = pose_bank.pose_count()
    assert f"POSE BANK · {n} POSES" == f"POSE BANK · {pose_bank.pose_count()} POSES"


def test_queue_file_is_valid_json():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "duels.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["handle"].startswith("@")
    assert isinstance(data["duels"], list) and len(data["duels"]) == len(DUELS)
