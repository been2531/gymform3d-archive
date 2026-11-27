"""tierlist_reel_negative — 릴스 QC 게이트의 음성 대조군(정지 그림 릴스).

같은 카드·같은 사운드를 쓰되 **애니메이션만 제거**하고 마지막 프레임 1장을 6초로
늘린 MP4를 만든다. 릴스 QC는 이 파일에서 반드시 FAIL(움직임/멈춘 구간)해야 한다.
→ tierlist_reel_qc.py 가 '무조건 PASS'가 아님을 증명한다.

  python3 tierlist_reel_negative.py
  python3 tierlist_reel_qc.py ../output/tierlist_reel_negative     # exit 1 이어야 정상
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tierlist_reel as R  # noqa: E402
from tierlist_gen import DEFAULT_HANDLE  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    qj = json.load(open(os.path.join(here, "topics.json"), encoding="utf-8"))
    topics = qj["topics"] if isinstance(qj, dict) else qj
    topic = next(t for t in topics if t["id"] == "neck_posture")
    topic["index"] = 1
    topic["handle"] = topic.get("handle") or DEFAULT_HANDLE

    out_dir = os.path.join(here, "..", "output", "tierlist_reel_negative")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "tierlist_reel_NEGATIVE_static.mp4")

    original = R.draw_frame
    R.draw_frame = lambda c, p, t: original(c, p, p["dur"])   # 모든 프레임 = 마지막 정지 상태
    try:
        p = R.render_reel(topic, out)
    finally:
        R.draw_frame = original
    p["negative_control"] = "static-frame reel (no animation)"
    with open(os.path.splitext(out)[0] + ".reel.layout.json", "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    print("OK negative", out)


if __name__ == "__main__":
    main()
