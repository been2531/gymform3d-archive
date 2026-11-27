"""tierlist_reel_negative — 릴스 QC 게이트의 음성 대조군. 반드시 FAIL 이어야 한다.

  --mode static (기본) : 같은 카드·같은 사운드, **애니메이션만 제거**하고 S 해설 컷 한
                         프레임을 13.5초로 늘린 MP4. 움직임/멈춘 구간에서 FAIL.
  --mode nocut         : 실제 렌더 결과의 layout에서 **S·F 해설 컷 요소를 삭제**한 사본.
                         구조(장면별 cut_meta/tag/name/why/note)와 카피 대조에서 FAIL.
                         (mp4는 --from으로 받은 실제 렌더를 그대로 가리킨다)

  python3 tierlist_reel_negative.py                        # static
  python3 tierlist_reel_qc.py ../output/tierlist_reel_negative --queue tierlist/topics.json
  python3 tierlist_reel_negative.py --mode nocut --from ../output/tierlist_reel/tierlist_reel_neck_posture.reel.layout.json
  python3 tierlist_reel_qc.py ../output/tierlist_reel_nocut --queue tierlist/topics.json
→ 두 경우 모두 exit 1 이어야 정상.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tierlist_reel as R  # noqa: E402
from tierlist_gen import DEFAULT_HANDLE  # noqa: E402


def make_static(out_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    qj = json.load(open(os.path.join(here, "topics.json"), encoding="utf-8"))
    topics = qj["topics"] if isinstance(qj, dict) else qj
    topic = next(t for t in topics if t["id"] == "neck_posture")
    topic["index"] = 1
    topic["handle"] = topic.get("handle") or DEFAULT_HANDLE

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "tierlist_reel_NEGATIVE_static.mp4")
    freeze_at = R.SCENE_S["t0"] + 1.30          # S 해설 컷 정착 프레임

    original = R.draw_frame
    R.draw_frame = lambda c, p, t: original(c, p, freeze_at)   # 모든 프레임 = 같은 1장
    try:
        p = R.render_reel(topic, out)
    finally:
        R.draw_frame = original
    p["negative_control"] = "static frame (no animation)"
    # stills는 정상 애니메이션 상태로 다시 저장한다 → 이 대조군은 '움직임' 게이트만 FAIL 해야 한다.
    settles = {"list": 4.90, "s": R.SCENE_S["t0"] + 1.30,
               "f": R.SCENE_F["t0"] + 1.30, "cta": R.SCENE_CTA["t0"] + 1.30}
    for k, tv in settles.items():
        R.render_still(p, tv, p["stills"][k])
    with open(os.path.splitext(out)[0] + ".reel.layout.json", "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    print("OK negative(static)", out)


def make_nocut(out_dir, src_layout):
    src = json.load(open(src_layout, encoding="utf-8"))
    lay = json.loads(json.dumps(src))
    lay["texts"] = [e for e in lay["texts"] if e["scene"] not in ("s", "f")]
    lay["stills"] = {k: v for k, v in (lay.get("stills") or {}).items() if k not in ("s", "f")}
    lay["still"] = (lay.get("stills") or {}).get("cta", src.get("still"))
    lay["negative_control"] = "cut scenes removed (missing s_why/f_why cuts)"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "tierlist_reel_NEGATIVE_nocut.reel.layout.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(lay, f, ensure_ascii=False, indent=1)
    print("OK negative(nocut)", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("static", "nocut"), default="static")
    ap.add_argument("--from", dest="src", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if a.mode == "static":
        out_dir = a.out or os.path.join(here, "..", "output", "tierlist_reel_negative")
        make_static(out_dir)
    else:
        if not a.src:
            raise SystemExit("--from <rendered *.reel.layout.json> is required for --mode nocut")
        out_dir = a.out or os.path.join(here, "..", "output", "tierlist_reel_nocut")
        make_nocut(out_dir, a.src)


if __name__ == "__main__":
    main()
