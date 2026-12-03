"""레이아웃 계약 — 모든 편의 잉크 박스가 세이프·컨테이너 안에 있고 겹침이 없는지."""
import duel_qc
import pose_bank
import render_duel as R

DUELS = R.load_duels()["duels"]


def plan_for(duel, drop_answer=False):
    return R.build_plan(duel, "@formcheck.ink", pose_bank.pose_count(), drop_answer=drop_answer)


def test_all_duels_layout_is_clean():
    for duel in DUELS:
        plan = plan_for(duel)
        layout = plan.to_json("x.mp4", {}, {}, {})
        fails = duel_qc.check_layout(layout)
        assert not fails, f"{duel['id']}: {fails[:6]}"


def test_scenes_are_three_phases_on_the_beat_grid():
    plan = plan_for(DUELS[0])
    scenes = plan.scenes
    assert [s["key"] for s in scenes] == ["question", "pick", "reveal"]
    assert scenes[0]["t0"] == 0.0 and scenes[-1]["t1"] == R.DUR
    for a, b in zip(scenes, scenes[1:]):
        assert a["t1"] == b["t0"]
    for s in scenes:
        assert abs((s["t0"] / R.BEAT) - round(s["t0"] / R.BEAT)) * R.BEAT < 0.02
        assert abs((s["t1"] / R.BEAT) - round(s["t1"] / R.BEAT)) * R.BEAT < 0.02


def test_every_text_has_a_scene_window():
    plan = plan_for(DUELS[3])
    win = {s["key"]: (s["t0"], s["t1"]) for s in plan.scenes}
    for e in plan.texts:
        w = win[e["scene"]]
        assert e["vis"][0] >= w[0] - 1e-6 and e["vis"][1] <= w[1] + 1e-6


def test_answer_bar_matches_the_data():
    for duel in DUELS:
        plan = plan_for(duel)
        pills = [e["text"] for e in plan.texts if e["role"] == "pill"]
        reasons = [e["text"] for e in plan.texts if e["role"] == "reason"]
        assert pills == [f"ANSWER {duel['answer']}"]
        assert reasons == [duel["reason"]]


def test_dropping_the_answer_bar_is_caught():
    """음성 대조군의 근거: 정답 명패를 빼면 레이아웃 게이트가 즉시 잡는다."""
    plan = plan_for(DUELS[0], drop_answer=True)
    layout = plan.to_json("x.mp4", {}, {}, {})
    fails = duel_qc.check_layout(layout)
    assert any("missing roles" in f and "pill" in f for f in fails), fails


def test_overlap_and_overflow_are_caught():
    """일부러 겹치고 넘치게 만든 레이아웃이 FAIL 인지(게이트 자체 검증)."""
    plan = plan_for(DUELS[0])
    layout = plan.to_json("x.mp4", {}, {}, {})
    layout["texts"][0]["rect"] = [0.0, 0.0, 2000.0, 40.0]        # 세이프 밖으로
    fails = duel_qc.check_layout(layout)
    assert any("reels UI safe" in f or "overflow" in f for f in fails), fails

    plan = plan_for(DUELS[0])
    layout = plan.to_json("x.mp4", {}, {}, {})
    a = layout["texts"][0]
    b = layout["texts"][1]
    b["rect"] = list(a["rect"])
    b["vis"] = list(a["vis"])
    fails = duel_qc.check_layout(layout)
    assert any("overlap" in f for f in fails), fails
