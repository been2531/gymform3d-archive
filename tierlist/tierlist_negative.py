"""tierlist_negative — QC 게이트가 '무조건 PASS'가 아님을 증명하는 음성 대조군.

정상 생성기(tierlist_gen.py)와 같은 카드/컨테이너를 쓰되, 한 장만 의도적으로
망가뜨린다: 이름 자동 축소 해제(가로 넘침) + 펀치라인을 이름 베이스라인에 겹쳐
배치(겹침) + 긴 문장 줄바꿈 해제(넘침). layout JSON은 동일 포맷으로 남기므로
  python3 tierlist_qc.py out/tierlist_negative
이 카드에서 반드시 FAIL을 내야 한다.

  python3 tierlist_negative.py --out out/tierlist_negative
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import skia

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tierlist_gen as G
import typo as T


def render_broken(topic, out_png):
    k = G.Card()
    c = k.c
    G.bg(c)

    k.text(topic["kicker"], 72, 168, name="black", size=27, color=T.DIM, tracking=3.4,
           container=[72, 122, G.W - 72, 190], role="kicker")
    k.text(topic["title_main"], 68, 306, name="display", size=112, color=T.WHITE,
           tracking=-3.0, shadow=(12, 130), container=[60, 190, G.W - 60, 326], role="title")
    k.text(topic["title_accent"], 68, 412, name="display", size=112, color=(255, 106, 26),
           tracking=-3.0, glow=((255, 80, 20), 45, 26), container=[60, 296, G.W - 60, 432],
           role="title")
    k.text(topic["subtitle"], 72, 470, name="semi", size=30, color=T.DIM, tracking=1.4,
           container=[72, 430, G.W - 72, 486], role="subtitle")
    c.drawLine(72, 520, G.W - 72, 520,
               skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 26), StrokeWidth=2))

    y = G.ROW_TOP
    for grade in G.TIER_ORDER:
        col, dark = G.TIER_STYLE[grade]
        items = topic["items"][grade]
        n = len(items)
        T.draw_round_rect(c, skia.Rect.MakeXYWH(72, y, G.TILE_W, G.ROW_H), 22, fill=col)
        T.draw_text(c, grade, 72 + G.TILE_W / 2, y + G.ROW_H / 2 + 44, name="display",
                    size=104, color=dark, align="center", tracking=-2)
        left = 72 + G.TILE_W + G.GAP
        avail = G.W - 72 - left
        cw = (avail - G.GAP * (n - 1)) / n
        for i, it in enumerate(items):
            x = left + i * (cw + G.GAP)
            card = [x, y, x + cw, y + G.ROW_H]
            G.glass(c, skia.Rect.MakeXYWH(x, y, cw, G.ROW_H), 22)
            T.draw_round_rect(c, skia.Rect.MakeXYWH(x, y + 22, 5, G.ROW_H - 44), 3,
                              fill=col, alpha=230)
            pad = 28 if n > 1 else 32
            group = f"{grade}{i + 1}"
            # (1) 자동 축소 없이 큰 이름 → 카드 가로 넘침
            k.text(it["name"], x + pad, y + 84, name="display", size=52, color=T.WHITE,
                   tracking=-0.6, container=card, role="item_name", group=group)
            # (2) 펀치라인을 같은 베이스라인에 → 이름과 겹침 + 줄바꿈 없이 → 가로 넘침
            k.text(it["note"], x + pad, y + 84, name="medium", size=26, color=T.DIM,
                   container=card, role="item_note", group=group)
        y += G.ROW_H + G.ROW_GAP

    T.draw_pill(c, G.W / 2, G.H - 118, "SAVE THIS", size=38, name="display", pad=48, h=80)
    k.text("SAVE THIS", G.W / 2, G.H - 118 + 38 * 0.36, name="display", size=38,
           color=(12, 12, 14), tracking=1.0, align="center",
           container=[G.W / 2 - 200, G.H - 158, G.W / 2 + 200, G.H - 78], role="cta")
    k.text(G.DEFAULT_HANDLE, G.W / 2, G.H - 38, name="bold", size=26, color=T.DIM, tracking=2.0,
           align="center", container=[G.SAFE, G.H - 60, G.W - G.SAFE, G.H - 14], role="handle")

    img = k.surf.makeImageSnapshot()
    arr = np.asarray(img.toarray())
    rgba = np.dstack([arr[:, :, :3][:, :, ::-1], np.full(arr.shape[:2] + (1,), 255, np.uint8)])
    s2 = skia.Surface(G.W, G.H)
    s2.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(rgba)), 0, 0)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    s2.makeImageSnapshot().save(out_png, skia.kPNG)

    layout = dict(id=topic["id"], out=out_png, w=G.W, h=G.H, safe=G.SAFE,
                  items=sum(len(v) for v in topic["items"].values()),
                  negative_control=True, runs=k.runs)
    with open(os.path.splitext(out_png)[0] + ".layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    return layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "topics.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "tierlist_negative"))
    a = ap.parse_args()
    topics = json.load(open(a.queue, encoding="utf-8"))["topics"]
    topic = next(t for t in topics if t["id"] == "neck_posture")
    png = os.path.join(a.out, "tierlist_NEGATIVE_overflow.png")
    lay = render_broken(topic, png)
    print("OK negative", png, "runs", len(lay["runs"]))


if __name__ == "__main__":
    main()
