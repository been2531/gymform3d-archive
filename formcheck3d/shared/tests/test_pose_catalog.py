"""카탈로그(exercise_catalog_db) · 로더(pose_catalog) 검증 테스트.

    python3 -m pytest work/avsb/shared/tests/test_pose_catalog.py -q

핵심은 **검사기가 장식이 아니라는 것**을 같이 증명하는 것이다:
  · 정상 DB 는 문제 0개
  · 일부러 망가뜨린 DB(없는 버텍스 그룹 / 범위 밖 model / 선언 안 한 A-B 차이 /
    legacy 수치 변조)는 반드시 문제를 낸다(음성 대조군)
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)

import pose_catalog as PC     # noqa: E402

AVSB = os.path.dirname(SHARED)


@pytest.fixture(scope="module")
def cat():
    return PC.load()


@pytest.fixture(scope="module")
def vgroups():
    return PC.load_vertex_groups()


# ---------------------------------------------------------------- 1. 정상
def test_catalog_validates_clean(cat):
    probs = PC.validate(cat)
    assert probs == [], "카탈로그 문제:\n" + "\n".join(probs)


def test_schema_and_counts(cat):
    assert cat["schema"] == "exercise_catalog_db/v1"
    assert len(cat["exercises"]) >= 30, "브리프 최소 20~30종"
    assert cat["summary"]["total"] == len(cat["exercises"])
    nos = [e["no"] for e in cat["exercises"]]
    assert nos == sorted(nos), "no 순서"
    for i, no in enumerate(nos, start=1):
        assert int(no) == i, "01 부터 번호가 끊기지 않아야 한다: %s" % no


def test_nine_patterns_all_covered(cat):
    pats = {e["pattern"]["primary"] for e in cat["exercises"]}
    assert set(cat["patterns"]) <= pats, set(cat["patterns"]) - pats
    for p in cat["patterns"]:
        assert cat["gaps"]["pattern_coverage"][p]["count"] >= 1


# ---------------------------------------------------------------- 2. 로더 API
def test_lookup_by_key_and_no(cat):
    ex = cat.get("chin_up")
    assert ex["no"] == "15"
    assert cat.by_no("15") is ex
    assert cat.by_no(15) is ex
    assert cat.get("15") is ex
    assert cat.get("no_such_exercise") is None
    assert cat.get("gaps")["pattern_coverage"]          # dict 키 조회도 그대로
    with pytest.raises(KeyError):
        cat.get_ex("no_such_exercise")


def test_hl_for_only_real_groups(cat, vgroups):
    groups = set(vgroups["groups"])
    for ex in cat["exercises"]:
        for var in ("A", "B"):
            h = PC.hl_for(cat, ex["key"], var)
            assert set(h["red"]) | set(h["green"]) <= groups, ex["key"]
            assert h["red"] or h["green"], "%s %s 점등 없음" % (ex["key"], var)


def test_angles_and_variant_table(cat):
    a = PC.angles(cat, "lateral_raise", "A")
    b = PC.angles(cat, "lateral_raise", "B")
    assert a["humeral_rotation_deg"] != b["humeral_rotation_deg"]
    assert a["elbow_flexion_deg"] == b["elbow_flexion_deg"], "선언 안 한 변수가 바뀌면 안 된다"
    tbl = PC.variant_table(cat, "lateral_raise")
    assert set(tbl) == set(cat.get("lateral_raise")["a_vs_b"]["variable_keys"])


def test_support_spec_and_pose_spec(cat):
    sp = PC.support_spec(cat, "squat_heels")
    assert sp["mode"] == "dual_foot" and sp["ap_tolerance_mm"] > 0
    ps = PC.pose_spec(cat, "squat_heels", "A")
    assert ps["support_mode"] == "forefoot", "A 변형은 앞발볼 지지"
    assert ps["variant"] == "A" and ps["id"] == "01A"
    assert ps["hl"]["red"] and not ps["hl"]["green"]


def test_single_variable_rule_machine_checked(cat):
    for ex in cat["exercises"]:
        A = ex["a_vs_b"]["A"]["angles"]
        B = ex["a_vs_b"]["B"]["angles"]
        diff = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
        assert diff == sorted(ex["a_vs_b"]["variable_keys"]), ex["key"]
        assert len(ex["a_vs_b"]["held_constant"]) >= 3


def test_measures_vocabulary_is_closed(cat):
    for ex in cat["exercises"]:
        for k, it in ex["standard"]["side"].items():
            assert k in cat["measures"]
            lo, hi = it["range"]
            assert lo <= it["model"] <= hi
        for var in ("A", "B"):
            for k in ex["a_vs_b"][var]["angles"]:
                assert k in cat["measures"], "%s %s" % (ex["key"], k)


# ---------------------------------------------------------------- 3. legacy 일치
def test_legacy_models_match(cat):
    legacy = {e["key"]: e for e in PC.load_legacy()["exercises"]}
    for key, le in legacy.items():
        ce = cat.get(key)
        assert ce["status"] == "existing" and ce["legacy_ref"] == key
        for name, it in le["standard"]["side"].items():
            if not isinstance(it, dict) or "model" not in it:
                continue
            assert ce["standard"]["side"][name]["model"] == pytest.approx(it["model"]), (key, name)
        assert ce["a_vs_b"]["variable"] == le["a_vs_b"]["variable"]
        assert {s["id"] for s in le["sources"]} <= {s["id"] for s in ce["sources"]}


def test_legacy_entries_keep_narrative(cat):
    """legacy 의 서술형 측면 항목(spine, chin_tuck …)이 버려지지 않고 side_notes 에 남는다."""
    legacy = {e["key"]: e for e in PC.load_legacy()["exercises"]}
    for key, le in legacy.items():
        text = {k for k, v in le["standard"]["side"].items() if not isinstance(v, dict)}
        got = set(cat.get(key)["standard"].get("side_notes") or {})
        assert text <= got, (key, text - got)


# ---------------------------------------------------------------- 4. 버텍스 그룹 스냅샷
def test_vertex_group_snapshot_integrity(vgroups):
    assert vgroups["count"] == len(vgroups["groups"])
    flat = [g for fam in vgroups["families"].values() for g in fam]
    assert sorted(flat) == sorted(vgroups["groups"])
    assert not vgroups["families"].get("unclassified"), vgroups["families"].get("unclassified")
    assert "Left_QUADS" in vgroups["groups"] and "GLUTES" in vgroups["groups"]
    # 2026-12-03 상체 근육 15종이 실제 그룹으로 들어왔다(마스크 빌더: shared/tools/build_upper_muscles.py).
    # 하나라도 빠지면 hl 이 조용히 무시되므로 스냅샷에서 같이 검사한다.
    for g in ("PECS_STERNAL", "PECS_CLAVICULAR", "LATS", "DELT_ANT", "DELT_LAT", "DELT_POST",
              "TRICEPS", "BICEPS", "TRAPS_UPPER", "TRAPS_MID_LOW", "GLUTE_MED",
              "FOREARM_FLEX", "RHOMBOIDS", "SERRATUS", "ROTATOR_CUFF"):
        assert g in vgroups["groups"], g


def test_hl_proxy_regions_documented(cat):
    """상체 전용 마스크가 생긴 영역은 proxy 가 아니라 실제 그룹을 가리켜야 한다."""
    proxy = cat["hl_rules"]["region_proxy"]
    for region in ("chest", "lats", "deltoid", "traps_upper", "traps_mid_low", "biceps",
                   "triceps", "glute_medius", "forearm_flex", "rhomboids", "serratus",
                   "rotator_cuff"):
        assert proxy[region]["quality"] == "good", region
    assert proxy["chest"]["groups"] == ["PECS_STERNAL", "PECS_CLAVICULAR"]
    assert proxy["biceps"]["groups"] == ["BICEPS"] and proxy["lats"]["groups"] == ["LATS"]
    # 2026-12-03 2차: 전거근도 프록시를 벗었다 — 영역 → 실제 그룹이 정확히 맞물린다
    assert proxy["serratus"]["groups"] == ["SERRATUS"]
    assert proxy["forearm_flex"]["groups"] == ["FOREARM_FLEX"]
    assert proxy["rhomboids"]["groups"] == ["RHOMBOIDS"]
    assert proxy["rotator_cuff"]["groups"] == ["ROTATOR_CUFF"]
    missing = cat["gaps"]["upper_body_muscle_patches"]["missing"]
    assert missing == [], missing


# ---------------------------------------------------------------- 5. 기존 렌더 스펙 회귀
def _iter_hl(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "hl" and isinstance(v, dict):
                yield v
            else:
                yield from _iter_hl(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_hl(v)


def test_existing_render_specs_use_real_groups(vgroups):
    """fc01~fc07 의 specs_*.json 에 적힌 hl 이름도 char1 에 실존해야 한다(과거 카드 회귀)."""
    groups = set(vgroups["groups"])
    seen, bad = 0, []
    for fc in sorted(os.listdir(AVSB)):
        d = os.path.join(AVSB, fc)
        if not (fc.startswith("fc") and os.path.isdir(d)):
            continue
        for name in sorted(os.listdir(d)):
            if not (name.startswith("specs") and name.endswith(".json")):
                continue
            try:
                data = json.load(open(os.path.join(d, name)))
            except Exception:
                continue
            for hl in _iter_hl(data):
                for color in ("red", "green"):
                    for g in hl.get(color) or []:
                        seen += 1
                        if g not in groups:
                            bad.append("%s/%s %s" % (fc, name, g))
    assert seen > 0, "기존 스펙에서 hl 을 찾지 못했다"
    # 2026-12-03 fc06 의 RECTUS_ABDOMINIS → CORE 수정으로 알려진 결함은 사라졌다.
    # 새 결함(없는 그룹 이름)이 생기면 여기서 잡는다.
    KNOWN = set()
    assert set(bad) <= KNOWN, set(bad) - KNOWN


def test_render_specs_mirror_catalog_hl(cat):
    """카드 스펙의 hl 은 카탈로그와 같아야 한다 — 두 곳이 갈라지면 한쪽만 고친 카드가 나간다.

    specs_*.json 은 solve 스크립트가 쓰지만 hl 은 solve 안에 상수로 복사되므로, DB 를 고치고
    스펙을 안 고치는 사고(2026-12-03 상체 마스크 교체 때 실제로 발생)를 기계로 막는다.
    """
    drift = []
    for fc in sorted(os.listdir(AVSB)):
        d = os.path.join(AVSB, fc)
        if not (fc.startswith("fc") and os.path.isdir(d)):
            continue
        for name in sorted(os.listdir(d)):
            if not (name.startswith("specs") and name.endswith(".json")):
                continue
            data = json.load(open(os.path.join(d, name)))
            for key, spec in data.items():
                if not isinstance(spec, dict) or not spec.get("hl"):
                    continue
                ex, var = spec.get("exercise"), spec.get("variant")
                if not ex or not var or cat.get(ex) is None:
                    continue
                want = PC.hl_for(cat, ex, var)
                got = spec["hl"]
                if (sorted(want["red"]) != sorted(got.get("red") or [])
                        or sorted(want["green"]) != sorted(got.get("green") or [])):
                    drift.append("%s/%s %s %s: spec=%s cat=%s" % (
                        fc, name, ex, var, got, {k: want[k] for k in ("red", "green")}))
    assert not drift, "스펙과 카탈로그 hl 불일치:\n" + "\n".join(drift)


# ---------------------------------------------------------------- 6. 음성 대조군
def _broken(cat, mutate):
    db = copy.deepcopy(dict(cat))
    mutate(db)
    return PC.validate(db)


def test_negative_missing_vertex_group(cat):
    def m(db):
        db["exercises"][0]["hl"]["B"]["green"] = ["QUADS"]     # 실제 이름은 Left_QUADS
    assert any("char1 버텍스 그룹에 없음" in p for p in _broken(cat, m))


def test_negative_model_outside_range(cat):
    def m(db):
        db["exercises"][1]["standard"]["side"]["knee_flexion_deg"]["model"] = 999
    probs = _broken(cat, m)
    assert any("range" in p and "밖" in p for p in probs)


def test_negative_undeclared_ab_difference(cat):
    def m(db):
        ex = db["exercises"][14]                                # 15 chin_up
        ex["a_vs_b"]["A"]["angles"]["torso_incline_deg"] = 20   # 변수 아님
    assert any("variable_keys" in p for p in _broken(cat, m))


def test_negative_legacy_drift(cat):
    def m(db):
        db["exercises"][0]["standard"]["side"]["hip_flexion_deg"]["model"] = 100  # legacy 122
    assert any("legacy" in p for p in _broken(cat, m))


def test_negative_unknown_measure_name(cat):
    def m(db):
        db["exercises"][2]["standard"]["side"]["hip_flexon_deg"] = \
            db["exercises"][2]["standard"]["side"].pop("hip_flexion_deg")
    assert any("measures 사전에 없음" in p for p in _broken(cat, m))


def test_negative_thumbless_forbidden(cat):
    def m(db):
        db["exercises"][3]["grip"]["thumb"] = "none"            # bench press
    assert any("썸리스" in p for p in _broken(cat, m))


def test_negative_no_source_url(cat):
    def m(db):
        db["exercises"][5]["sources"][0]["url"] = ""
    assert any("url" in p for p in _broken(cat, m))


# ---------------------------------------------------------------- 7. 기구 수치 = equipment.py
def test_equipment_specs_match_module(cat):
    import equipment as EQ
    for eq_id, ref in (("barbell_olympic", "olympic"), ("barbell_deadlift", "deadlift"),
                       ("barbell_women", "women")):
        spec = cat["equipment"][eq_id]["spec"]
        for k, v in EQ.BARBELL_SPECS[ref].items():
            if k in spec:
                assert spec[k] == pytest.approx(v)
    for eq_id, ref in (("bench_flat", "flat_standard"), ("bench_incline_30", "adjustable_30")):
        spec = cat["equipment"][eq_id]["spec"]
        for k, v in EQ.BENCH_SPECS[ref].items():
            if k in spec:
                assert spec[k] == pytest.approx(v)


# ---------------------------------------------------------------- 8. CLI
def test_cli_check_exit_zero():
    r = subprocess.run([sys.executable, os.path.join(SHARED, "pose_catalog.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 problems" in r.stdout


def test_cli_coverage_json():
    r = subprocess.run([sys.executable, os.path.join(SHARED, "pose_catalog.py"),
                        "--coverage", "--json"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert rep["total"] >= 30 and len(rep["pattern_counts"]) == 9
