"""tierlist_qc — 등급표 카드 넘침·겹침 0 검사.

tierlist_gen.py가 남긴 `*.layout.json`(래스터 글리프 잉크 박스)과 실제 PNG를
대조해 검사한다.

  · 규격      : 1080×1920 PNG, 파일 크기 > 40 KB
  · 구조      : 7개 아이템(name/note 쌍), 헤더/CTA/핸들 존재, 잘림(truncated) 없음
  · 카피      : subtitle 숫자 = 실제 아이템 수, kicker PROTOCOL 번호 = 큐 순서, 핸들 = 브랜드
  · 넘침      : 모든 텍스트 잉크 박스 ⊂ 카드 컨테이너 ⊂ 안전영역(48 px)
  · 겹침      : 텍스트 잉크 박스끼리 교차 면적 0 px²
  · 실측      : 각 박스 안에 실제 잉크 픽셀이 존재 (분산 ≥ 6)
  · 최소 크기 : item_name ≥ 24 px, item_note ≥ 22 px

사용: python3 tierlist_qc.py out/            (폴더의 모든 layout.json)
      python3 tierlist_qc.py out/ --queue topics.json --handle @formcheck.ink
종료 코드: 실패 1 / 통과 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import PIL.Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tierlist_copy  # noqa: E402   (s_why/f_why 카피 계약)

W, H = 1080, 1920
SAFE = 48
TOL = 1.5


def overlaps(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def ink_present(png_rgb, rect, min_std=6.0, min_ink=25):
    x0, y0, x1, y1 = [int(round(v)) for v in rect]
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(png_rgb.shape[1], max(x1, x0 + 1)); y1 = min(png_rgb.shape[0], max(y1, y0 + 1))
    crop = png_rgb[y0:y1, x0:x1].astype(np.float32)
    if crop.size == 0:
        return False, 0.0
    lum = crop @ np.array([0.299, 0.587, 0.114])
    std = float(lum.std())
    bg = float(np.median(lum))
    ink = float((np.abs(lum - bg) > 18).sum())
    return (std >= min_std and ink >= min_ink), std


def check_card(layout_path, queue=None, handle=None):
    layout = json.load(open(layout_path, encoding="utf-8"))
    png_path = layout["out"]
    fails, warns = [], []
    if not os.path.exists(png_path):
        return dict(card=layout.get("id"), ok=False, fails=[f"png missing: {png_path}"], warns=[])
    img = PIL.Image.open(png_path).convert("RGB")
    if img.size != (W, H):
        fails.append(f"size {img.size} != {(W, H)}")
    if os.path.getsize(png_path) < 40_000:
        fails.append("file too small (<40KB)")
    rgb = np.asarray(img)

    runs = layout["runs"]
    by_role = {}
    for r in runs:
        by_role.setdefault(r["role"], []).append(r)

    for role, n in (("kicker", 1), ("title", 2), ("subtitle", 1), ("cta", 1), ("handle", 1)):
        if len(by_role.get(role, [])) != n:
            fails.append(f"{role}: expected {n}, got {len(by_role.get(role, []))}")
    for role in ("item_name", "item_note"):
        groups = {r.get("group") for r in by_role.get(role, [])}
        if len(groups) != 7:
            fails.append(f"{role}: expected 7 item groups, got {len(groups)}")
    if {r.get("group") for r in by_role.get("item_name", [])} != {r.get("group") for r in by_role.get("item_note", [])}:
        fails.append("item_name / item_note group mismatch")

    # 카피 일관성 (큐가 주어지면): subtitle 숫자 = 아이템 수, kicker PROTOCOL 번호 = 순서, 핸들 = 브랜드
    if queue is not None:
        tid = layout.get("id")
        ids = [t["id"] for t in queue]
        if tid in ids:
            tp = queue[ids.index(tid)]
            n_items = sum(len(v) for v in tp["items"].values())
            sub = (by_role.get("subtitle") or [{"text": ""}])[0]["text"]
            nums = re.findall(r"(\d+)", sub.split("·")[-1])
            if not nums:
                warns.append(f"subtitle has no count: {sub!r}")
            elif int(nums[-1]) != n_items:
                fails.append(f"subtitle count {nums[-1]} != {n_items} items: {sub!r}")
            km = re.search(r"PROTOCOL\s*(\d+)", (by_role.get("kicker") or [{"text": ""}])[0]["text"])
            if km and int(km.group(1)) != ids.index(tid) + 1:
                fails.append(f"kicker protocol {km.group(1)} != queue position {ids.index(tid) + 1}")
    if handle:
        hot = (by_role.get("handle") or [{"text": ""}])[0]["text"]
        if hot != handle:
            fails.append(f"handle {hot!r} != brand {handle!r}")

    min_size = {"item_name": 24.0, "item_note": 22.0}
    for r in runs:
        x0, y0, x1, y1 = r["rect"]
        cx0, cy0, cx1, cy1 = r["container"]
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            fails.append(f"degenerate ink box: {r['text'][:24]!r}")
            continue
        if x0 < cx0 - TOL or x1 > cx1 + TOL:
            fails.append(f"horizontal overflow: {r['text'][:26]!r} {x0:.1f}..{x1:.1f} vs {cx0:.1f}..{cx1:.1f}")
        if y0 < cy0 - TOL or y1 > cy1 + TOL:
            fails.append(f"vertical overflow: {r['text'][:26]!r} {y0:.1f}..{y1:.1f} vs {cy0:.1f}..{cy1:.1f}")
        if x0 < SAFE - TOL or x1 > W - SAFE + TOL or y0 < 0 or y1 > H:
            fails.append(f"out of safe area: {r['text'][:26]!r}")
        if r.get("truncated"):
            fails.append(f"truncated copy: {r['text'][:26]!r}")
        if r["role"] in min_size and r["size"] < min_size[r["role"]] - 1e-6:
            fails.append(f"{r['role']} font {r['size']} < {min_size[r['role']]}")
        ok, std = ink_present(rgb, r["rect"])
        if not ok:
            fails.append(f"no ink pixels for {r['text'][:26]!r} (std {std:.1f})")

    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            a, b = runs[i]["rect"], runs[j]["rect"]
            ov = overlaps(a, b)
            if ov > 1.0:
                fails.append(f"overlap {ov:.0f}px2: {runs[i]['text'][:18]!r} x {runs[j]['text'][:18]!r}")

    # 카드 컨테이너끼리 겹침/안전영역 이탈
    seen = set()
    for r in runs:
        key = tuple(round(v, 1) for v in r["container"])
        if key in seen or r["role"] not in ("item_name", "item_note"):
            continue
        seen.add(key)
        cx0, cy0, cx1, cy1 = key
        if cx0 < SAFE - TOL or cx1 > W - SAFE + TOL:
            fails.append(f"card outside safe area: {key}")
    cards = sorted({tuple(round(v, 1) for v in r["container"]) for r in runs if r["role"] == "item_name"})
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            if overlaps(cards[i], cards[j]) > 1.0:
                fails.append(f"card overlap: {cards[i]} x {cards[j]}")

    return dict(card=layout.get("id"), ok=not fails, fails=fails, warns=warns,
                runs=len(runs), png=png_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--json", default="")
    ap.add_argument("--queue", default="", help="topics.json — 카피 일관성 검사")
    ap.add_argument("--handle", default="", help="기대 브랜드 핸들")
    a = ap.parse_args()
    queue = None
    if a.queue:
        qj = json.load(open(a.queue, encoding="utf-8"))
        queue = qj["topics"] if isinstance(qj, dict) else qj
    paths = sorted(glob.glob(os.path.join(a.folder, "*.layout.json")))
    if not paths:
        print("no layout.json found in", a.folder)
        sys.exit(1)
    results = [check_card(p, queue, a.handle) for p in paths]
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    for r in results:
        flag = "PASS" if r["ok"] else "FAIL"
        print(f"[{flag}] {r['card']:22s} runs={r.get('runs', 0):3d}")
        for f in r["fails"][:12]:
            print("        -", f)
    # s_why / f_why 해설 카피 계약(15종 전량)
    copy_fails = tierlist_copy.validate(queue) if queue else []
    if queue:
        print(f"\nCOPY: {len(queue)} topics, {len(copy_fails)} fail(s)")
        for f in copy_fails:
            print("        -", f)
    print(f"\nQC: {len(ok)}/{len(results)} cards clean (overflow 0, overlap 0)")
    if a.json:
        json.dump(dict(total=len(results), passed=len(ok), failed=len(bad), results=results,
                       copy=dict(topics=len(queue or []), fails=copy_fails)),
                  open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report:", a.json)
    sys.exit(0 if not bad and not copy_fails else 1)


if __name__ == "__main__":
    main()
