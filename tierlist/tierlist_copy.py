"""tierlist_copy — S·F 해설 한 줄(`s_why` / `f_why`) 자동 생성기 + 검증기.

카드(tierlist_gen.py)는 등급표만 보여주고 "왜"는 말하지 않는다. 릴스 12~15초 확장 컷은
**S티어 1위가 왜 1위인지**와 **F티어 최악이 왜 최악인지**를 한 줄로 말한다. 그 카피를
주제 데이터(`topics.json`)에 데이터로 박아 두어, 렌더러·QC가 같은 문자열을 본다.

  · `WHY_BANK`   : 15종 주제별로 검수된 한 줄(있으면 이걸 쓴다)
  · `derive()`   : 뱅크에 없는 새 주제는 아이템 note에서 결정적으로 생성(폴백)
  · `generate()` : 큐 전체에 s_why/f_why/source 를 채운다 (`--write`로 topics.json 갱신)
  · `validate()` : 길이·문자셋·중복·아이템 정합성 검사 (`tierlist_qc.py`가 호출)

정합성 규칙
  * S 1위   = `items["S"][0]`   → `s_why`
  * F 최악  = `items["F"][-1]`  → `f_why`
  * 두 문장은 그 아이템의 note를 그대로 반복하지 않는다(카드와 릴스가 같은 말을 두 번 하지 않게).

사용:
  python3 tierlist/tierlist_copy.py --queue tierlist/topics.json --check     # 검사만
  python3 tierlist/tierlist_copy.py --queue tierlist/topics.json --write     # 채워 넣기
  python3 tierlist/tierlist_copy.py --queue tierlist/topics.json --write --force  # 뱅크로 덮어쓰기
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

# 한 줄 해설 뱅크 — 영어 소문자 문장, 구체 수치·행동, 감탄사 없음.
# 형식: id -> (S 1위 이유, F 최악 이유)
WHY_BANK = {
    "neck_posture": (
        "10 seconds an hour resets the joint your phone rounds forward.",
        "A brace holds you up, so your own muscles stop showing up.",
    ),
    "sleep_recovery": (
        "One fixed wake time anchors every other clock in the body.",
        "Sleeping in on Sunday hands Monday a jet lag you paid for.",
    ),
    "shoulder_pain": (
        "The rotator cuff is the muscle desk work never loads.",
        "Flared elbows grind the tendon that already hurts, set after set.",
    ),
    "lower_back": (
        "Hips that hinge take the load your lower back was carrying.",
        "Wear the belt all day and the muscles that brace go quiet.",
    ),
    "warmup": (
        "The lift itself, lighter, rehearses the pattern you are about to load.",
        "Leg day is the day cold tissue meets the heaviest bar.",
    ),
    "cardio": (
        "40 minutes you can talk through builds the engine you keep.",
        "No extra fat burned, just a harder session and a bigger appetite.",
    ),
    "protein": (
        "Complete protein, cheapest per gram, and hard to overcook.",
        "Muscle is built across the day; one huge meal cannot bank it.",
    ),
    "mobility": (
        "Two minutes at the bottom buys range you can actually stand up with.",
        "Cold tissue does not lengthen, it guards. Warm it, then move.",
    ),
    "desk_setup": (
        "Raise the screen and eight hours of neck flexion disappear.",
        "Two hours on the couch beats any stretch you do afterwards.",
    ),
    "knee_pain": (
        "One leg at a time loads the muscle and spares the joint.",
        "Pain that gets louder every run is a signal, not a test.",
    ),
    "posture_myths": (
        "No position survives eight hours; the next posture is the fix.",
        "Fixing a body you never load keeps it exactly as it is.",
    ),
    "fat_loss": (
        "Protein keeps you full and keeps the muscle the scale is counting.",
        "Liquid days strip water, then the weight comes back as fat.",
    ),
    "grip": (
        "Hanging is the one grip test your body cannot fake.",
        "Tendons need steady load; volume spikes tear them.",
    ),
    "hips": (
        "90 seconds a side undoes the sitting that shortened them.",
        "The IT band is a tendon; rolling it hardens what you wanted loose.",
    ),
    "pre_workout": (
        "Seven hours of sleep beats every scoop in the store.",
        "Caffeine without food: jitters first, crash at the third set.",
    ),
}

# 폴백 틀 — 뱅크에 없는 새 주제도 큐에 바로 넣을 수 있게(문장은 note에서 만든다).
FALLBACK_S = "{note}. That one move carries the whole protocol."
FALLBACK_F = "{note}. That is the habit to drop first."

MAX_WORDS = 14
MAX_CHARS = 96


def s_item(topic):
    return topic["items"]["S"][0]


def f_item(topic):
    return topic["items"]["F"][-1]


def _sentence(note: str) -> str:
    s = note.strip().rstrip(".")
    return s[:1].upper() + s[1:] if s else s


def derive(topic):
    """뱅크가 없을 때 note에서 결정적으로 만드는 폴백 한 줄."""
    return (FALLBACK_S.format(note=_sentence(s_item(topic)["note"])),
            FALLBACK_F.format(note=_sentence(f_item(topic)["note"])))


def build_entry(topic, force=False):
    """주제 하나의 (s_why, f_why, source). 기존 값이 유효하면 존중한다."""
    sid = topic.get("id")
    bank = WHY_BANK.get(sid)
    if bank and (force or not topic.get("s_why") or not topic.get("f_why")):
        return bank[0], bank[1], "bank"
    if topic.get("s_why") and topic.get("f_why"):
        return topic["s_why"], topic["f_why"], topic.get("why_source") or "queue"
    s, f = derive(topic)
    return s, f, "derived"


def generate(queue, force=False):
    """큐의 모든 주제에 s_why/f_why/s_why_source를 채운다. (변경 수, 폴백 수) 반환."""
    changed = derived = 0
    for tp in queue:
        s, f, src = build_entry(tp, force=force)
        if tp.get("s_why") != s or tp.get("f_why") != f or tp.get("why_source") != src:
            tp["s_why"], tp["f_why"], tp["why_source"] = s, f, src
            changed += 1
        if src == "derived":
            derived += 1
    return changed, derived


def _ascii(s):
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def validate(queue):
    """큐 전체 해설 카피 검사. 실패 메시지 리스트(빈 리스트 = 통과)를 돌려준다."""
    fails, seen = [], {}
    ids = [t.get("id") for t in queue]
    for tp in queue:
        tid = tp.get("id")
        for key, label in (("s_why", "S"), ("f_why", "F")):
            v = tp.get(key)
            if not v or not str(v).strip():
                fails.append(f"{tid}: {key} missing")
                continue
            v = str(v)
            if not _ascii(v):
                fails.append(f"{tid}: {key} must be ASCII English")
            if "\n" in v or "  " in v:
                fails.append(f"{tid}: {key} must be a single clean line")
            words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", v))
            if words < 6:
                fails.append(f"{tid}: {key} too thin ({words} words)")
            if words > MAX_WORDS:
                fails.append(f"{tid}: {key} {words} words > {MAX_WORDS}")
            if len(v) > MAX_CHARS:
                fails.append(f"{tid}: {key} {len(v)} chars > {MAX_CHARS}")
            if v != v.strip():
                fails.append(f"{tid}: {key} has edge whitespace")
            dup = seen.get(v.lower())
            if dup and dup != tid:
                fails.append(f"{tid}: {key} duplicates {dup}'s copy")
            seen[v.lower()] = tid
        # 아이템 정합성: S 1위 / F 최악의 note를 그대로 반복하지 않는다
        try:
            if tp.get("s_why") and tp["s_why"].strip().lower().startswith(
                    s_item(tp)["note"].strip().lower()[:18]):
                fails.append(f"{tid}: s_why repeats the card note")
            if tp.get("f_why") and tp["f_why"].strip().lower().startswith(
                    f_item(tp)["note"].strip().lower()[:18]):
                fails.append(f"{tid}: f_why repeats the card note")
        except (KeyError, IndexError):
            fails.append(f"{tid}: items missing S/F")
    if len(queue) and len([i for i in ids if i]) != len(queue):
        fails.append("queue has topics without id")
    return fails


def load(path):
    qj = json.load(open(path, encoding="utf-8"))
    topics = qj["topics"] if isinstance(qj, dict) else qj
    return qj, topics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "topics.json"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true", help="기존 값을 뱅크로 덮어쓴다")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    qj, topics = load(a.queue)
    changed, derived = generate(topics, force=a.force)
    fails = validate(topics)
    print(f"copy: {len(topics)} topics, updated {changed}, fallback {derived}, "
          f"fails {len(fails)}")
    for t in topics:
        print(f"  {t['id']:15s} S[{s_item(t)['name']}] {t.get('s_why')}")
        print(f"  {'':15s} F[{f_item(t)['name']}] {t.get('f_why')}")
    for f in fails:
        print("  -", f)
    if a.write and changed:
        body = qj if isinstance(qj, dict) else {"topics": topics}
        if isinstance(body, dict):
            body["version"] = max(2, int(body.get("version", 1)))
        with open(a.queue, "w", encoding="utf-8") as fh:
            json.dump(body, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print("written:", a.queue)
    if a.json:
        json.dump(dict(total=len(topics), updated=changed, fallback=derived, fails=fails,
                       entries=[dict(id=t["id"], s_name=s_item(t)["name"],
                                     f_name=f_item(t)["name"], s_why=t.get("s_why"),
                                     f_why=t.get("f_why"), source=t.get("why_source"))
                                for t in topics]),
                  open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report:", a.json)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
