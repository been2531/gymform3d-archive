"""pose_catalog — 전 종목 운동역학 카탈로그 로더·검증기. **Blender 불필요**.

`exercise_catalog_db.json`(빌더 `tools/build_catalog.py` 산출)을 읽어서
렌더·솔버·QC 가 같은 숫자를 보게 한다. 이 모듈은 값을 새로 만들지 않는다 —
DB 에 없는 것을 여기서 기본값으로 채우면 두 곳의 숫자가 갈라진다.

    import pose_catalog as PC
    cat = PC.load()
    ex = cat.get("chin_up")            # 또는 cat.by_no("15")
    ex["a_vs_b"]["variable"]
    PC.hl_for(cat, "pullup_top", "A")  # {"red": [...], "green": [...]}  (char1 실존 이름만)
    PC.angles(cat, "chin_up", "B")     # {"elbow_flexion_top_deg": 40, ...}  표준+A/B 오버라이드
    PC.support_spec(cat, "chin_up")    # com_validator.evaluate 에 넘길 모드·허용오차
    PC.validate(cat)                   # 문제 목록(빈 리스트면 정상)

CLI:
    python3 work/avsb/shared/pose_catalog.py --check
    python3 work/avsb/shared/pose_catalog.py --coverage
    python3 work/avsb/shared/pose_catalog.py --show chin_up
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "exercise_catalog_db.json")
VGROUPS_PATH = os.path.join(HERE, "char1_vertex_groups.json")
LEGACY_PATH = os.path.join(HERE, "exercise_biomechanics_standard.json")

CONFIDENCE = ("measured", "derived", "consensus", "estimated", "inherited")
REQUIRED = ("no", "key", "title_ko", "pattern", "main_view", "cuts", "standard",
            "a_vs_b", "com", "equipment", "grip", "hl", "camera", "qc_rules", "sources")


# ---------------------------------------------------------------- 로더
class Catalog(dict):
    """dict 이지만 키 접근을 문서화한다(원본 JSON 구조 그대로)."""

    path = None

    @property
    def exercises(self):
        return self["exercises"]

    def by_no(self, no):
        no = str(no).zfill(2)
        for e in self.exercises:
            if e["no"] == no:
                return e
        raise KeyError("no %r not in catalog" % (no,))

    def get(self, key, default=None):
        """dict 키 조회 + 종목(key/no) 조회. `cat.get("chin_up")` 과 `cat.get("gaps")` 둘 다 된다."""
        if isinstance(key, str) and "exercises" in self:
            for e in self.exercises:
                if e["key"] == key or e["no"] == key.zfill(2):
                    return e
        return dict.get(self, key, default)

    def get_ex(self, key_or_no):
        if not isinstance(key_or_no, str):
            raise TypeError("key must be str")
        for e in self.exercises:
            if e["key"] == key_or_no or e["no"] == key_or_no.zfill(2):
                return e
        raise KeyError("exercise %r not in catalog" % (key_or_no,))

    def keys(self):  # noqa: A003 - dict 호환
        return [e["key"] for e in self.exercises]

    def by_pattern(self, pattern):
        return [e for e in self.exercises if e["pattern"]["primary"] == pattern]


def load(path=None):
    with open(path or DB_PATH) as f:
        data = json.load(f)
    cat = Catalog(data)
    cat.path = path or DB_PATH
    return cat


def load_vertex_groups(path=None):
    with open(path or VGROUPS_PATH) as f:
        return json.load(f)


def load_legacy(path=None):
    with open(path or LEGACY_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------- 조회
def hl_for(cat, key, variant="B"):
    """변형(A/B)의 하이라이트 그룹. DB 에 적힌 이름을 그대로 돌려준다(검증은 validate)."""
    ex = cat.get_ex(key)
    v = ex["hl"].get(variant)
    if v is None:
        raise KeyError("%s: hl.%s 없음" % (key, variant))
    return {"red": list(v.get("red") or []), "green": list(v.get("green") or []),
            "why": v.get("why")}


def angles(cat, key, variant="auto"):
    """표준 model 값 + 변형 오버라이드. variant='auto' 면 수치가 있는 쪽(B)을 쓴다."""
    ex = cat.get_ex(key)
    out = {k: v["model"] for k, v in ex["standard"]["side"].items()}
    if variant in ("A", "B"):
        out.update(ex["a_vs_b"][variant]["angles"])
    return out


def variant_table(cat, key):
    """A/B 비교표: {측정항목: (A, B)} — 카드에 실을 수치."""
    ex = cat.get_ex(key)
    a, b = ex["a_vs_b"]["A"]["angles"], ex["a_vs_b"]["B"]["angles"]
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b))}


def support_spec(cat, key):
    """com_validator.evaluate 에 넘길 지지 모드·허용오차 묶음."""
    ex = cat.get_ex(key)
    c = ex["com"]
    return dict(mode=c["support_mode"], reference=c.get("reference", "all"),
                ap_tolerance_mm=c.get("tolerance_mm"),
                min_margin_mm=c.get("min_margin_mm"),
                a_mode=c.get("a_mode"), b_mode=c.get("b_mode", c["support_mode"]),
                note=c.get("note"))


def pose_spec(cat, key, variant="B"):
    """렌더 스펙(fc01~fc07 의 specs_XX.json 항목)에 바로 넣을 수 있는 최소 묶음."""
    ex = cat.get_ex(key)
    v = ex["hl"][variant]
    c = ex["com"]
    return dict(id="%s%s" % (ex["no"], variant), variant=variant,
                support_mode=c.get("a_mode") if variant == "A" and c.get("a_mode") else c["support_mode"],
                angles=angles(cat, key, variant),
                hl={"red": list(v.get("red") or []), "green": list(v.get("green") or [])},
                com_tol_mm=c.get("tolerance_mm"), com_min_margin_mm=c.get("min_margin_mm"),
                label=ex["a_vs_b"][variant].get("label"))


def regions_missing(cat):
    """hl 이 프록시로 대체된 영역 목록(카드 품질 결함 후보)."""
    g = cat.get("hl_rules", {}).get("region_proxy", {})
    return {k: v for k, v in g.items() if v.get("quality") != "good"}


# ---------------------------------------------------------------- 검증
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate(cat=None, vgroups=None, legacy=None, check_deps=True):
    """카탈로그 전수 검증 → 문제 문자열 목록. 빈 리스트면 정상."""
    cat = cat or load()
    vgroups = vgroups or load_vertex_groups()
    if legacy is None:
        try:
            legacy = load_legacy()
        except OSError:
            legacy = None
    problems = []
    P = problems.append

    if cat.get("schema") != "exercise_catalog_db/v1":
        P("schema: exercise_catalog_db/v1 이 아님 (%r)" % (cat.get("schema"),))
    for k in ("version", "title", "measures", "patterns", "equipment", "exercises"):
        if k not in cat:
            P("top: 필수 키 %r 없음" % (k,))
    measures = cat.get("measures", {})
    patterns = cat.get("patterns", {})
    equipment = cat.get("equipment", {})
    grips = cat.get("grips", {})
    groups = set(vgroups.get("groups") or [])
    if not groups:
        P("vertex groups: 목록이 비었다")
    modes = set()
    if check_deps:
        try:
            sys.path.insert(0, HERE)
            import com_validator as CV
            modes = set(CV.SUPPORT_MODES)
        except Exception as exc:                     # pragma: no cover
            P("com_validator import 실패: %s" % (exc,))

    nos, keys = set(), set()
    for ex in cat.get("exercises", []):
        tag = "%s/%s" % (ex.get("no"), ex.get("key"))
        for k in REQUIRED:
            if k not in ex:
                P("%s: 필수 키 %r 없음" % (tag, k))
        no, key = ex.get("no"), ex.get("key")
        if no in nos:
            P("%s: no 중복" % tag)
        if key in keys:
            P("%s: key 중복" % tag)
        nos.add(no); keys.add(key)

        # --- 패턴·뷰·컷
        pat = (ex.get("pattern") or {}).get("primary")
        if pat not in patterns:
            P("%s: pattern.primary %r 가 patterns 에 없음" % (tag, pat))
        if not ex.get("cuts"):
            P("%s: cuts 비었음" % tag)
        cam = ex.get("camera") or {}
        for v in cam.get("views") or []:
            if v not in ("side", "front", "three_quarter", "side_full", "front_full",
                         "front_45", "front_45_shoulder", "three_quarter_top",
                         "front_top", "side_top", "foot_closeup", "hand_closeup",
                         "side_elbow_closeup", "side_hip_closeup", "side_knee_closeup",
                         "side_pelvis_closeup", "side_lumbar_closeup", "side_torso_closeup",
                         "side_shoulder_closeup", "side_rib_closeup", "front_shoulder_closeup",
                         "front_knee_closeup", "side_front_knee_closeup", "side_full"):
                P("%s: camera view %r 미지원" % (tag, v))

        # --- 각도표
        side = (ex.get("standard") or {}).get("side") or {}
        if not side:
            P("%s: standard.side 비었음" % tag)
        for name, it in side.items():
            P_ = lambda m: P("%s: side.%s %s" % (tag, name, m))
            if name not in measures:
                P_("가 measures 사전에 없음")
                continue
            if not isinstance(it, dict):
                P_("dict 아님"); continue
            rng, model = it.get("range"), it.get("model")
            if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and all(_num(x) for x in rng)):
                P_("range 는 숫자 2개"); continue
            if not _num(model):
                P_("model 이 숫자 아님"); continue
            lo, hi = float(rng[0]), float(rng[1])
            if lo > hi:
                P_("range 역순 [%g, %g]" % (lo, hi))
            if not (lo <= float(model) <= hi):
                P_("model %g 이 range [%g, %g] 밖" % (model, lo, hi))
            b_lo, b_hi = measures[name]["bounds"]
            for val, nm in ((lo, "range.lo"), (hi, "range.hi"), (float(model), "model")):
                if not (b_lo <= val <= b_hi):
                    P_("%s %g 이 물리 범위 [%g, %g] 밖" % (nm, val, b_lo, b_hi))
            if it.get("confidence") not in CONFIDENCE:
                P_("confidence %r 미지원" % (it.get("confidence"),))
            src = it.get("src")
            if not (isinstance(src, list) and src):
                if it.get("confidence") != "estimated":
                    P_("src 비었음 (confidence=estimated 가 아니면 출처 필요)")
            elif it.get("confidence") == "inherited" and "legacy" not in src:
                P_("confidence=inherited 인데 src 에 legacy 없음")
            elif it.get("confidence") != "inherited" and "legacy" in src:
                P_("src legacy 인데 confidence=inherited 아님")
            if not it.get("why"):
                P_("why 비었음")

        # --- A vs B
        avb = ex.get("a_vs_b") or {}
        if not avb.get("variable"):
            P("%s: a_vs_b.variable 비었음" % tag)
        for var in ("A", "B"):
            h = avb.get(var) or {}
            if not h.get("label"):
                P("%s: a_vs_b.%s.label 비었음" % (tag, var))
            if not h.get("means"):
                P("%s: a_vs_b.%s.means 비었음" % (tag, var))
        A = (avb.get("A") or {}).get("angles") or {}
        B = (avb.get("B") or {}).get("angles") or {}
        # 한쪽 변형에서만 측정한 항목(예: A 의 hip_lift 에 딸린 delta)도 '차이'로 선언해야 한다.
        diff = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
        vk = sorted(avb.get("variable_keys") or [])
        if diff != vk:
            P("%s: variable_keys %s != 실제 수치 차이 %s" % (tag, vk, diff))
        for k, v in list(A.items()) + list(B.items()):
            if k not in measures:
                P("%s: A/B %r 가 measures 에 없음" % (tag, k))
                continue
            if not _num(v):
                P("%s: A/B %r 값이 숫자 아님" % (tag, k))
                continue
            b_lo, b_hi = measures[k]["bounds"]
            if not (b_lo <= float(v) <= b_hi):
                P("%s: A/B %s=%g 물리 범위 밖" % (tag, k, v))
        if len(avb.get("held_constant") or []) < 3:
            P("%s: held_constant 가 3개 미만" % tag)
        if not avb.get("measured_proof"):
            P("%s: measured_proof 비었음" % tag)

        # --- CoM
        com = ex.get("com") or {}
        mode = com.get("support_mode")
        if modes and mode not in modes:
            if not com.get("custom_note"):
                P("%s: support_mode %r 가 com_validator 에 없고 custom_note 도 없음" % (tag, mode))
        if not _num(com.get("tolerance_mm")) or com["tolerance_mm"] <= 0:
            P("%s: com.tolerance_mm 은 양수" % tag)
        if not _num(com.get("min_margin_mm")):
            P("%s: com.min_margin_mm 숫자 아님" % tag)
        if not com.get("note"):
            P("%s: com.note 비었음" % tag)

        # --- 기구·그립
        eq = ex.get("equipment") or {}
        for k in eq.get("kinds") or []:
            if k not in equipment:
                P("%s: equipment.kinds %r 가 사전에 없음" % (tag, k))
        if not _num(eq.get("load_kg")):
            P("%s: equipment.load_kg 숫자 아님" % tag)
        if eq.get("load_source") not in (cat.get("load_sources") or {}):
            P("%s: equipment.load_source %r 가 load_sources 에 없음" % (tag, eq.get("load_source")))
        if not eq.get("floor"):
            P("%s: equipment.floor 비었음(바닥 기준면)" % tag)
        grip = ex.get("grip") or {}
        if grip.get("style") not in grips:
            P("%s: grip.style %r 가 grips 에 없음" % (tag, grip.get("style")))
        if grip.get("style") == "none" and grip.get("width_mm"):
            P("%s: 그립 없음인데 width_mm 지정" % tag)
        if grip.get("style") != "none" and not _num(grip.get("width_mm")):
            if grip.get("width_mm") is not None:
                P("%s: grip.width_mm 는 숫자 또는 null" % tag)
            elif grip.get("width_ratio") is not None:
                P("%s: width_mm 없이 width_ratio 만 있음" % tag)
        if grip.get("thumb") == "none" and ex.get("exercise_id") in (cat.get("thumbless_forbidden") or []):
            P("%s: 금지된 썸리스 그립" % tag)

        # --- hl
        for var in ("A", "B"):
            h = (ex.get("hl") or {}).get(var) or {}
            if set(h) - {"red", "green", "why"}:
                P("%s: hl.%s 에 알 수 없는 키 %s" % (tag, var, sorted(set(h) - {"red", "green", "why"})))
            for color in ("red", "green"):
                for g in h.get(color) or []:
                    if g not in groups:
                        P("%s: hl.%s.%s %r 가 char1 버텍스 그룹에 없음" % (tag, var, color, g))
            if not ((h.get("red") or []) or (h.get("green") or [])):
                P("%s: hl.%s 가 비었다(점등 없음)" % (tag, var))
            if not h.get("why"):
                P("%s: hl.%s.why 비었음" % (tag, var))

        # --- 출처·QC
        srcs = ex.get("sources") or []
        if len(srcs) < 2:
            P("%s: sources 2개 이상 필요" % tag)
        for s in srcs:
            if not s.get("id"):
                P("%s: source id 없음" % tag)
            if not str(s.get("url") or "").startswith("http"):
                P("%s: source %r url http 아님" % (tag, s.get("id")))
            if not s.get("supports"):
                P("%s: source %r supports 없음" % (tag, s.get("id")))
        qc = ex.get("qc_rules") or []
        if not qc:
            P("%s: qc_rules 비었음" % tag)
        ids = [r.get("id") for r in qc]
        if len(set(ids)) != len(ids):
            P("%s: qc_rules id 중복" % tag)

    # --- 패턴 전수 커버리지
    used = {e["pattern"]["primary"] for e in cat.get("exercises", [])}
    for p in patterns:
        if p not in used:
            P("pattern %r 를 쓰는 종목이 없음" % p)

    # --- legacy 일치(01~14)
    if legacy:
        leg = {e["key"]: e for e in legacy["exercises"]}
        cat_ex = {e["key"]: e for e in cat.get("exercises", [])}
        for key, le in leg.items():
            if key not in cat_ex:
                P("legacy %r 가 카탈로그에 없음" % keyword_safe(key))
                continue
            ce = cat_ex[key]
            if ce.get("status") != "existing" or ce.get("legacy_ref") != key:
                P("%s: legacy 종목인데 status/legacy_ref 불일치" % key)
            for name, it in le["standard"]["side"].items():
                if not (isinstance(it, dict) and _num(it.get("model"))):
                    continue          # 서술형 항목은 side_notes 로 옮긴다
                got = (ce["standard"]["side"].get(name) or {}).get("model")
                if got is None:
                    P("%s: legacy 측정항목 %s 누락" % (key, name))
                elif abs(float(got) - float(it.get("model", got))) > 1e-9:
                    P("%s: %s model %s != legacy %s" % (key, name, got, it.get("model")))
            if ce["a_vs_b"]["variable"] != le["a_vs_b"]["variable"]:
                P("%s: a_vs_b.variable 이 legacy 와 다름" % key)
            lid = {s["id"] for s in le.get("sources", [])}
            cid = {s["id"] for s in ce.get("sources", [])}
            if lid - cid:
                P("%s: legacy source 누락 %s" % (key, sorted(lid - cid)))

    # --- 기구 수치가 equipment.py 와 같은가
    if check_deps:
        try:
            sys.path.insert(0, HERE)
            import equipment as EQ
            for eq_id, ref in (("barbell_olympic", "olympic"), ("barbell_deadlift", "deadlift"),
                               ("barbell_women", "women")):
                spec = cat["equipment"][eq_id]["spec"]
                py = EQ.BARBELL_SPECS[ref]
                for k, v in spec.items():
                    if k in py and abs(float(py[k]) - float(v)) > 1e-9:
                        P("equipment %s.%s=%s != equipment.py %s" % (eq_id, k, v, py[k]))
            for eq_id, ref in (("bench_flat", "flat_standard"), ("bench_incline_30", "adjustable_30")):
                spec = cat["equipment"][eq_id]["spec"]
                for k, v in EQ.BENCH_SPECS[ref].items():
                    if k in spec and abs(float(spec[k]) - float(v)) > 1e-9:
                        P("equipment %s.%s=%s != equipment.py %s" % (eq_id, k, spec[k], v))
            for k, v in cat["equipment"]["pullup_bar"]["spec"].items():
                if k in EQ.PULLUP_SPECS["standard"] and abs(float(v) - float(EQ.PULLUP_SPECS["standard"][k])) > 1e-9:
                    P("equipment pullup_bar.%s=%s != equipment.py %s" % (k, v, EQ.PULLUP_SPECS['standard'][k]))
        except Exception as exc:                     # pragma: no cover
            P("equipment import 실패: %s" % (exc,))

    return problems


def keyword_safe(s):
    return s


# ---------------------------------------------------------------- 리포트
def coverage_report(cat=None):
    cat = cat or load()
    exs = cat["exercises"]
    by_pat = {}
    for e in exs:
        by_pat.setdefault(e["pattern"]["primary"], []).append(e["no"])
    conf = {}
    for e in exs:
        for it in e["standard"]["side"].values():
            conf[it["confidence"]] = conf.get(it["confidence"], 0) + 1
    return dict(
        total=len(exs), existing=sum(1 for e in exs if e["status"] == "existing"),
        new=sum(1 for e in exs if e["status"] == "new"),
        patterns={k: sorted(v) for k, v in sorted(by_pat.items())},
        pattern_counts={k: len(v) for k, v in sorted(by_pat.items())},
        confidence_counts=dict(sorted(conf.items(), key=lambda kv: -kv[1])),
        sources=len({s["id"] for e in exs for s in e["sources"]}),
        hl_proxy_regions=sorted(regions_missing(cat)),
        measure_vocab=len(cat["measures"]),
    )


def main():
    ap = argparse.ArgumentParser(description="formcheck 운동역학 카탈로그 로더·검증기")
    ap.add_argument("--check", action="store_true", help="전수 검증(문제 있으면 exit 1)")
    ap.add_argument("--coverage", action="store_true", help="커버리지 리포트")
    ap.add_argument("--show", metavar="KEY", help="한 종목의 A/B·CoM·hl 요약")
    ap.add_argument("--json", action="store_true", help="--coverage 를 JSON 으로")
    a = ap.parse_args()
    cat = load()
    if a.check:
        probs = validate(cat)
        for p in probs:
            print("FAIL", p)
        print("OK %d exercises, %d problems" % (len(cat["exercises"]), len(probs)))
        raise SystemExit(1 if probs else 0)
    if a.coverage:
        rep = coverage_report(cat)
        if a.json:
            print(json.dumps(rep, ensure_ascii=False, indent=1))
        else:
            print("총 %d종 (기존 %d / 신규 %d) · 출처 %d종 · 측정어휘 %d"
                  % (rep["total"], rep["existing"], rep["new"], rep["sources"], rep["measure_vocab"]))
            for k, v in rep["pattern_counts"].items():
                print("  %-16s %2d  %s" % (k, v, ", ".join(rep["patterns"][k])))
            print("  confidence", rep["confidence_counts"])
            print("  hl 프록시 영역", ", ".join(rep["hl_proxy_regions"]))
        return
    if a.show:
        ex = cat.get_ex(a.show)
        print("%s %s — %s" % (ex["no"], ex["key"], ex["title_ko"]))
        print(" pattern", ex["pattern"], "| view", ex["main_view"], "| cuts", ex["cuts"])
        print(" variable:", ex["a_vs_b"]["variable"])
        for k, (va, vb) in variant_table(cat, ex["key"]).items():
            u = cat["measures"][k]["unit"] if k in cat["measures"] else "?"
            print("   %-32s A=%-7s B=%-7s %s" % (k, va, vb, u))
        print(" com", support_spec(cat, ex["key"]))
        print(" hl A", hl_for(cat, ex["key"], "A"))
        print(" hl B", hl_for(cat, ex["key"], "B"))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
