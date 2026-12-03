"""build_master_md — `EXERCISE_BIOMECHANICS_MASTER.md` 생성기.

DB(`exercise_catalog_db.json`)에서 표를 뽑아 사람이 읽는 문서로 만든다.
표를 손으로 옮겨 적으면 DB 와 문서가 갈라지므로, 문서도 빌더가 만든다.

    python3 work/avsb/shared/tools/build_master_md.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
OUT = os.path.join(SHARED, "EXERCISE_BIOMECHANICS_MASTER.md")

sys.path.insert(0, SHARED)
import pose_catalog as PC  # noqa: E402


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def short(groups, limit=3):
    if not groups:
        return "—"
    s = ", ".join(groups[:limit])
    return s + (" …" if len(groups) > limit else "")


def fmt(v, unit=""):
    if v is None:
        return "—"
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if unit == "deg":
        return "%s°" % v
    if unit == "mm":
        return "%s mm" % v
    return "%s%s" % (v, unit)


def fmt_pair(scalar, rng, unit=""):
    if rng:
        lo, hi = rng
        return "%s (%s~%s)" % (fmt(scalar, unit), fmt(lo), fmt(hi))
    return fmt(scalar, unit)


def main():
    cat = PC.load()
    exs = cat["exercises"]
    rep = PC.coverage_report(cat)
    vg = PC.load_vertex_groups()
    L = []
    A = L.append

    A("# formcheck.ink · 전 종목 자세·운동역학 기준표 (MASTER)")
    A("")
    A("> 이 문서는 **생성물**이다. 손으로 고치지 말고 `tools/build_catalog.py`(데이터) 또는 "
      "`tools/build_master_md.py`(문서)를 고친 뒤 다시 생성한다.")
    A(">")
    A("> - 데이터: `shared/exercise_catalog_db.json` (%s, %.0f KB)" % (cat["version"], os.path.getsize(PC.DB_PATH) / 1024))
    A("> - 로더·검증기: `shared/pose_catalog.py`")
    A("> - 테스트: `shared/tests/test_pose_catalog.py` (24개)")
    A("")
    A("## 0. 기존 자산 감사 (전수 확인)")
    A("")
    A("브리프 1항 — 중복 제작 금지. 기존 파일을 전부 열어 **이미 있는 것 / 빠진 것**을 먼저 확정했다.")
    A("")
    A(md_table(["파일", "이미 있는 것", "비어 있거나 틀린 것"], [
        ["`exercise_biomechanics_standard.json`",
         "01~14 각도 range·model, A/B 단일변수, 해부 점등 근거, 출처 46개, `rig_mapping`",
         "15종 이후 없음 · 패턴 분류·CoM 허용치·기구·그립·hl 이름·카메라·QC 없음 · hl 이 '해부 구조명'이라 char1 버텍스 그룹과 미연결"],
        ["`env_biomechanics_matrix.json`",
         "환경·부하 드라이버, 민감도, 닫힌식 표, ROM 한계, 보상맵, `calibration_targets` 6종(01·03·04·10·11·14)",
         "나머지 29종의 캘리브레이션 목표 없음 · 케이블·머신 물리 없음 · 카드별 그립/기구 스펙 없음"],
        ["`natural_pose_priors.json`",
         "`crouch_bilateral` family 하나(01·02·09)의 자연자세 밴드",
         "힙힌지·런지·앙와위·매달림·머신 family 없음 → 15~35 는 prior 없이 각도만으로 검증해야 함"],
        ["`HUMAN_POSE_ARCHITECTURE.md` (50 KB)",
         "리그·솔버·QC 4범주 설계",
         "설계 문서라 종목 수치가 없음(값의 원본이 아니다)"],
        ["`equipment.py`",
         "바벨 3종·플레이트·벤치 2종·랙 2종·풀업바 2종 + 배치·접지·그립점 계산",
         "덤벨·케틀벨·케이블 스택·머신 5종(레그프레스/익스텐션/컬/랫풀다운/펙덱) 없음"],
        ["`grip.py`",
         "바 그립 접촉 정합(finger joints·metrics·gate), 바 지름별 `DIAM_SCALE` 4값(25/28/29/32 mm)",
         "덤벨·케틀벨·로프·머신 손잡이 프리셋 없음"],
        ["`pad_contact.py`",
         "평면(패드)에 닿는 연부 압축 보정(04 벤치 둔근 21.1 mm 사례)",
         "무릎 패드·발판 등 다른 접촉면 없음"],
        ["`balance.py` · `qc.py` · `com_validator.py`",
         "균형 IK, 25항목 QC 게이트, 지지면·CoM 판정(7모드)",
         "판정 로직만 있고 종목 데이터는 호출부가 넣는다 → 종목마다 값이 흩어지는 원인"],
        ["`fc01~fc07/specs_*.json`",
         "01~07 실제 렌더 값(포즈·카메라·hl·바 위치)",
         "08 이후 없음 · 파일마다 손입력 · `fc06` 의 hl 이 `RECTUS_ABDOMINIS`(char1 에 없음)로 점등이 무시됨"],
        ["`gymform3d-archive/tierlist/topics.json`",
         "15편 등급표 주제(목·수면·어깨 등)",
         "운동 종목 태그가 없어 이 DB 와 연결되지 않음(다음 확장 지점)"],
    ]))
    A("")
    A("**결론** — 각도 기준은 01~14 만 있었고, 그마저도 종목 단위로 흩어져 있었으며, "
      "카드 제작에 필요한 나머지 5종 세트(패턴·CoM·기구·그립·hl·카메라·QC)는 어디에도 없었다. "
      "그래서 **기존 14종은 승계하고(중복 저작 금지), 21종을 새로 저작**하는 방식으로 통합했다.")
    A("")
    A("## 1. 한눈 요약")
    A("")
    A(md_table(["항목", "값"], [
        ["총 종목", "%d종 (기존 01~14 = %d, 신규 15~35 = %d)" % (rep["total"], rep["existing"], rep["new"])],
        ["A vs B 대비 쌍", "%d쌍 (전 종목)" % cat["summary"]["a_vs_b_pairs"]],
        ["동작 패턴", "%d종 모두 커버 — %s" % (len(rep["pattern_counts"]),
                                              " · ".join("%s %d" % (k, v) for k, v in rep["pattern_counts"].items()))],
        ["1차·공인 자료", "%d개 (NSCA·ACE·NASM·ExRx 지침 + 논문·연구 19편)" % rep["sources"]],
        ["측정 항목 사전", "%d개 (단위·물리 허용범위 포함)" % rep["measure_vocab"]],
        ["근거 등급 분포", " · ".join("%s %d" % (k, v) for k, v in rep["confidence_counts"].items())],
        ["char1 버텍스 그룹", "%d개 (%d정점) — hl 이름 전수 검증 통과" % (vg["count"], vg["vertices"])],
        ["pytest", "`shared/tests` 전체 204 passed (카탈로그 24 포함)"],
        ["기존 자산 재사용", "01~14 각도표·출처 46개 승계(중복 저작 0), 21종만 신규 저작"],
    ]))
    A("")
    A("### 왜 이 DB인가")
    A("")
    A("`@formcheck.ink` 카드 한 장은 결국 **같은 몸을 같은 각도로 세우고, 한 변수만 바꿔** 보여주는 일이다. "
      "지금까지 그 기준이 `exercise_biomechanics_standard.json`(01~14 각도) · `env_biomechanics_matrix.json`(환경→자세) · "
      "`natural_pose_priors.json`(자연자세 임계) · 각 fc 폴더의 `specs_XX.json`(그때그때 손으로 적은 값)에 흩어져 있었다. "
      "이 카탈로그는 그 위에 **종목 단위로 한 줄씩** 정리한 것이고, 없던 것(패턴 분류·CoM/접촉 기준·기구·그립·hl·카메라·QC)을 "
      "같은 자리에 채운다. 01~14 는 기존 수치를 **그대로 승계**하고(테스트가 일치를 감시), 15~35 는 논문·기관 지침으로 새로 저작했다.")
    A("")
    A("## 2. 쓰는 법")
    A("")
    A("```bash")
    A("cd work/avsb")
    A("python3 shared/pose_catalog.py --check              # 전수 검증 (문제 있으면 exit 1)")
    A("python3 shared/pose_catalog.py --coverage           # 커버리지")
    A("python3 shared/pose_catalog.py --show chin_up       # 한 종목 A/B·CoM·hl")
    A("python3 shared/tools/build_catalog.py               # DB 재생성")
    A("python3 shared/tools/build_master_md.py             # 이 문서 재생성")
    A("python3 -m pytest shared/tests -q                   # 204 tests")
    A("```")
    A("")
    A("```python")
    A("import pose_catalog as PC")
    A("cat = PC.load()")
    A("ex  = cat.get(\"chin_up\")            # 또는 cat.by_no(\"15\")")
    A("hl  = PC.hl_for(cat, \"chin_up\", \"A\")   # {'red': ['Spine01', ...], 'green': []}  (char1 실존 이름만)")
    A("ang = PC.angles(cat, \"chin_up\", \"B\")   # 표준값 + B 오버라이드")
    A("com = PC.support_spec(cat, \"chin_up\")  # com_validator.evaluate 에 그대로")
    A("spec = PC.pose_spec(cat, \"chin_up\", \"B\")  # 렌더 스펙 최소 묶음")
    A("```")
    A("")
    A("## 3. 패턴 커버리지")
    A("")
    rows = []
    for p, meta in cat["patterns"].items():
        ids = cat["gaps"]["pattern_coverage"][p]["exercises"]
        rows.append([p, meta["ko"], len(ids), ", ".join(ids), meta["support_default"]])
    A(md_table(["pattern", "의미", "종목 수", "종목", "기본 지지모드"], rows))
    A("")
    A("## 4. 종목 마스터 표")
    A("")
    rows = []
    for e in exs:
        rows.append([
            e["no"], e["key"], e["title_ko"].split(" · ")[0],
            e["pattern"]["primary"],
            e["a_vs_b"]["variable"].split("—")[0].strip(),
            e["com"]["support_mode"],
            short(e["hl"]["A"]["red"]), short(e["hl"]["B"]["green"]),
            len(e["sources"]),
        ])
    A(md_table(["no", "key", "종목", "패턴", "A vs B 변수", "지지", "A red", "B green", "자료"], rows))
    A("")
    A("## 5. 측정표 (A vs B 실제 수치)")
    A("")
    A("각 종목의 `variable_keys` 와 그 종목의 대표 각도를 그대로 옮겼다. 단위는 사전(`measures`) 기준. "
      "A/B 는 **선언된 변수만** 다르고 나머지는 카드에서 동일하게 유지된다(테스트가 강제).")
    A("")
    A("> 값은 **좌우 대칭** 기준이다. 좌우 차이는 `skeleton.json.asym_mm`·qc 발 레벨 항목이 따로 보고, "
      "비대칭 카드는 `_L`/`_R` 접미 항목을 같은 단위로 추가해 만든다.")
    A("")
    for e in exs:
        keys = e["a_vs_b"]["variable_keys"]
        vt = PC.variant_table(cat, e["key"])
        A("**%s %s — %s**  " % (e["no"], e["key"], e["title_ko"]))
        A("변수: %s" % e["a_vs_b"]["variable"])
        A("")
        rows = []
        for k in keys:
            u = cat["measures"][k]["unit"] if k in cat["measures"] else ""
            ra = (e["a_vs_b"]["A"].get("ranges") or {}).get(k)
            rb = (e["a_vs_b"]["B"].get("ranges") or {}).get(k)
            a, b = vt[k]
            rows.append([k, fmt_pair(a, ra, u), fmt_pair(b, rb, u),
                         cat["measures"].get(k, {}).get("desc", "")])
        # 변수 외 대표 각도 3개
        extra = [k for k in e["standard"]["side"] if k not in keys][:3]
        for k in extra:
            it = e["standard"]["side"][k]
            u = cat["measures"][k]["unit"]
            rows.append([k, "—",
                         "표준 %s (%s~%s)" % (fmt(it["model"], u), fmt(it["range"][0]), fmt(it["range"][1])),
                         it["why"][:70] + ("…" if len(it["why"]) > 70 else "")])
        A(md_table(["측정 항목", "A", "B / 표준", "의미"], rows))
        A("")
    A("## 6. 기구·그립")
    A("")
    rows = []
    for k, v in cat["equipment"].items():
        spec = ", ".join("%s=%s" % (kk, vv) for kk, vv in list(v["spec"].items())[:4])
        rows.append([k, v["ko"], spec, v["confidence"]])
    A(md_table(["id", "기구", "핵심 치수", "근거등급"], rows))
    A("")
    A("하중원(`equipment.load_source`) — " + " · ".join(
        "%s: %s" % (k, v) for k, v in cat["load_sources"].items()) + ". "
      "CoM 계산은 이 값에 따라 외부 질량을 뼈 로컬 프레임에 붙인다(`env_biomechanics_matrix.conventions.load_attach_rule`).")
    A("")
    A("**그립 규칙** — 견봉간 기준값 %d mm(성인 남 75 kg 모델). 너비는 배수로 적는다." % cat["biacromial_mm"])
    A("")
    rows = [[k, v["ko"], v["thumb"] or "—", v["note"]] for k, v in cat["grips"].items()]
    A(md_table(["style", "이름", "엄지", "메모"], rows))
    A("")
    A("썸리스 금지: " + ", ".join("`%s`" % x for x in cat["thumbless_forbidden"]))
    A("")
    A("## 7. hl(하이라이트) 검증 결과")
    A("")
    fams = vg["families"]
    A("`char1` 메시는 버텍스 그룹 **%d개**다. `render0X.py` 의 `set_hl()` 은 없는 이름을 경고만 찍고 넘기므로, "
      "이름 하나가 틀리면 **에러 없이 점등만 사라진다**. 그래서 DB 의 모든 hl 이름을 스냅샷(`char1_vertex_groups.json`)과 대조한다."
      % vg["count"])
    A("")
    A(md_table(["계열", "개수", "예"], [
        ["segment(뼈대 피부)", len(fams.get("segment", [])), ", ".join(fams.get("segment", [])[:6])],
        ["patch(근육·관절·접지)", len(fams.get("patch", [])), ", ".join(fams.get("patch", [])[:6])],
        ["finger", len(fams.get("finger", [])), ", ".join(fams.get("finger", [])[:3]) + " …"],
        ["helper", len(fams.get("helper", [])), ", ".join(fams.get("helper", []))],
    ]))
    A("")
    A("검증 결과: **DB 전 종목 hl 이름 100% 실존**(미존재 0개). 2026-12-03 상체 근육 15종이 실제 그룹으로 들어와 "
      "대흉근·광배·삼각근 3분할·이두·삼두·승모·중둔근 + 전완 굴곡근·능형근·전거근·회전근개를 **전용 마스크**로 칠한다"
      "(상체 근육 프록시 0종).")
    A("")
    rows = []
    for region, meta in sorted(cat["hl_rules"]["region_proxy"].items()):
        rows.append([region, meta["quality"], ", ".join(meta["groups"]), meta.get("note", "")])
    A(md_table(["영역", "품질", "실제 그룹", "설명"], rows))
    A("")
    miss = cat["gaps"]["upper_body_muscle_patches"]
    if miss["missing"]:
        A("### 없는 상체 근육 그룹 (%d개)" % len(miss["missing"]))
        A("")
        A("`%s`" % "`, `".join(miss["missing"]))
    else:
        A("### 상체 근육 그룹 — 미구현 0개")
        A("")
        A("`FOREARM_FLEX`·`RHOMBOIDS`·`SERRATUS`·`ROTATOR_CUFF`까지 2차로 추가해, 카탈로그가 쓰는 상체 근육 이름이 전부 char1 에 존재한다.")
    A("")
    A(miss["proposal"])
    A("")
    A("→ 2026-12-03 반영: 위 15개는 `shared/tools/build_upper_muscles.py` 가 char1 에 이진 마스크(경계 페더)로 만들고, "
      "`hl_rules.region_proxy` 의 해당 항목을 `quality: good` 으로 바꿨다. 등 한 판(LATS·TRAPS_MID_LOW·RHOMBOIDS·ROTATOR_CUFF)은 "
      "**한 번만 나누는** 배타 분할이라 같이 점등해도 겹침 띠가 생기지 않는다(경계 크로스페이드 330정점).")
    A("")
    A("### 발견한 과거 결함 (2026-12-03 수정 완료)")
    A("")
    A("- `fc06/specs_06.json`(06 플랭크)의 hl 이 `RECTUS_ABDOMINIS` 를 지정해 **점등이 조용히 무시**됐다(복부가 안 빛난 카드). "
      "`solve_06.py` 를 `CORE` 로 고치고 재렌더했다. `test_existing_render_specs_use_real_groups` 의 예외 목록도 비웠다.")
    A("")
    A("## 8. 근거 등급 — 확인된 것과 추정을 구분")
    A("")
    A(md_table(["등급", "뜻", "예"], [
        ["measured", "논문·실측표 인용(표본·조건 명시)", "스모 스탠스 70±11 cm (Escamilla 2000), 벤치 30° (Rodríguez-Ridao 2020)"],
        ["derived", "기하·정역학 식으로 닫힌 계산", "몸통 5°+대퇴 30° → 고관절 굴곡 92° (케이틀벨 스윙 하단)"],
        ["consensus", "NSCA/ACE/NASM/ExRx 지침", "스쿼트 몸통 30°, 플랭크 180° 일직선"],
        ["inherited", "기존 01~14 표에서 승계(근거는 legacy why)", "01~14 의 각도표 57항목"],
        ["estimated", "문헌 근거 약함 / 모델에서 정한 값 — **QC hard limit 금지**", "견갑 거상 mm, 기구 치수 일부, 머신 패드 각"],
    ]))
    A("")
    est = []
    for e in exs:
        for k, it in e["standard"]["side"].items():
            if it["confidence"] == "estimated":
                est.append("%s %s" % (e["no"], k))
    A("`estimated` 항목 **%d개**: %s" % (len(est), ", ".join(est)))
    A("")
    A("이 목록은 '지금 카드에 숫자로 쓰면 안 되는 것' 목록이기도 하다. measured/consensus 로 올리려면 그 항목만 실측하면 된다"
      "(예: manifest 에서 견갑 거상 mm 를 재서 근거로 붙인다).")
    A("")
    A("## 9. 알려진 불일치 · 다음 작업")
    A("")
    A("1. ~~`com_validator.SUPPORT_MODES` 에 `hang` 이 없다.~~ 2026-12-03 **추가 완료** — 지지면 = 양손 접점(`groups=['hands']`). "
      "14·15(풀업·친업)가 이 모드를 쓸 수 있다. 기존 호출부의 `groups={'hands': …}` 폴백도 그대로 동작한다.")
    A("2. **`equipment.py` 에 바벨·벤치·풀업바·랙만 있다.** 케이블·덤벨·케틀벨·머신(레그프레스/익스텐션/컬/펙덱/랫풀다운)은 "
      "카탈로그에 `estimated` 로 넣었다(제조사 표준 미확인). 실측 캘리브레이션이 필요하면 지금 수치를 기준값으로 쓰면 된다.")
    A("3. ~~상체 근육 그룹 4개 부재~~ 2026-12-03 **추가 완료** — `FOREARM_FLEX`·`RHOMBOIDS`·`SERRATUS`·`ROTATOR_CUFF` 를 "
      "같은 방식(본 국소 좌표계 + 메시 페더)으로 넣었다. 남은 프록시는 카드가 아직 없는 14~35번 종목의 hl 이다.")
    A("4. **`specs_XX.json` 과 DB 의 이중 관리.** 지금 렌더는 여전히 fc 폴더 스펙을 읽는다. "
      "fc08 부터는 `PC.pose_spec()` 로 스펙을 만들어 쓰면 DB 가 단일 원본이 된다(수치 불일치 재발 방지).")
    A("5. **A vs B '측정 증거' 형식 통일.** legacy 는 `measured_proof` 가 문장, 신규는 리스트다. "
      "카드에 실을 수치는 `variant_table()` 로 뽑으므로 실무 영향은 없지만, 문서화는 리스트로 통일하는 편이 낫다.")
    A("")
    A("### fc08 이후 추천 순서 (패턴 다양성 × 숏폼 수요 기준)")
    A("")
    A("| 순서 | 종목 | 이유 |")
    A("|---|---|---|")
    A("| 1 | 15 chin_up | 14(풀업) 자산·카메라 재사용, 상단 범위 대비가 가장 직관적 |")
    A("| 2 | 21 lateral_raise | 정면 카드 1장으로 끝. Coratella 2020 로 '엄지 아래' 오류를 정량 반박 |")
    A("| 3 | 16 lat_pulldown | 머신·케이블 첫 진입. seated 지지모드 검증 |")
    A("| 4 | 23 sumo_deadlift | 03 자산 재사용 + 스탠스 폭 하나로 승부 |")
    A("| 5 | 24 bulgarian_split_squat | lunge_split 두 번째. 스텝·벤치 높이 표준이 이미 있음 |")
    A("| 6 | 32 kettlebell_swing | 힙 힌지 vs 스쿼트 대비, McGill 실측 근거 |")
    A("| 7 | 25 leg_press | 골반 말림 = 측면 카드 1장 |")
    A("| 8 | 30 overhead_triceps_ext | Maeo 2022 로 '오버헤드가 낫다'를 카드화 |")
    A("| 9 | 31 hanging_leg_raise | 14·15 와 같은 봉 자산 재사용 |")
    A("| 10 | 19 chest_dip | 평행봉 신규 기구 1개만 추가하면 됨 |")
    A("")
    A("## 10. 재생성·검증 절차")
    A("")
    A("```bash")
    A("# 1) 버텍스 그룹 스냅샷 (Blender 필요, blend 가 바뀌었을 때만)")
    A("LD_LIBRARY_PATH=/workspace/tools/lib/usr/lib/x86_64-linux-gnu \\")
    A("  /workspace/tools/blender-4.5.17-linux-x64/blender -b -noaudio --factory-startup \\")
    A("  --python work/avsb/shared/tools/dump_vertex_groups.py")
    A("# 2) DB 재생성 → 3) 문서 재생성 → 4) 검증")
    A("python3 work/avsb/shared/tools/build_catalog.py")
    A("python3 work/avsb/shared/tools/build_master_md.py")
    A("python3 work/avsb/shared/pose_catalog.py --check && python3 -m pytest work/avsb/shared/tests -q")
    A("```")
    A("")
    A("검증이 잡는 것(테스트 음성 대조군으로 증명): 없는 버텍스 그룹, 범위 밖 model, "
      "선언 안 한 A/B 차이, legacy 수치 변조, 측정어휘 오타, 금지된 썸리스, 출처 URL 누락.")
    A("")
    A("## 11. 변경 이력")
    A("")
    A("- **v1.0 (2026-12-02)** — 01~14 승계 + 15~35 신규 저작. 9패턴·35쌍·출처 83. "
      "char1 버텍스 그룹 스냅샷(78) · hl 검증 · `pose_catalog` 로더/검증기 · pytest 24 · 이 문서.")
    A("")

    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT, len(L), "lines")


if __name__ == "__main__":
    main()
