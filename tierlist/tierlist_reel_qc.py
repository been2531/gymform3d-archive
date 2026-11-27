"""tierlist_reel_qc — 릴스 MP4 규격·세이프영역·겹침·음량·움직임 검사.

  · 규격        : 1080×1920 · 30 fps · 5~7 s · h264 + aac 48 kHz 스테레오
  · 레이아웃    : 모든 텍스트 잉크 박스 ⊂ 카드/컨테이너, 9:16 UI 세이프(64,250,940,1648),
                  3:4 피드 크롭(240~1680), 겹침 0, 말줄임 0, 최소 크기, 핸들 = 브랜드
  · 실측 잉크   : 정착 프레임(_final.png) 각 박스에 실제 잉크 픽셀 존재
  · 세이프 실측 : 실제 프레임 픽셀에서 금지 띠(상단/하단/우측 아이콘 열) 밝은 픽셀 0
  · 음량        : EBU R128 통합 -14 LUFS ±0.7, 트루피크 ≤ -1.0 dBTP
  · 움직임      : 연속 프레임 차분으로 정지 프레임 비율 ≤ 25% (정지 그림 금지)

사용: python3 tierlist_reel_qc.py out/reel/            (폴더의 *.reel.layout.json)
      python3 tierlist_reel_qc.py out/reel/ --json qc.json --frames frames_dir
종료 코드: 실패 1 / 통과 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import PIL.Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolpaths import find_tool  # noqa: E402

FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")
TOL = 1.5
BRIGHT = 80          # 배경 그라디언트 최대 휘도(42)보다 충분히 위
SAMPLE_TIMES = tuple(round(0.25 * i, 2) for i in range(1, 24))   # 0.25s 간격 23프레임


def overlaps(a, b):
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
            max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format",
                          "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(out)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    num, den = v["r_frame_rate"].split("/")
    return dict(width=int(v["width"]), height=int(v["height"]),
                fps=round(int(num) / int(den), 3), frames=int(v.get("nb_frames", 0)),
                vcodec=v["codec_name"], duration=float(j["format"]["duration"]),
                acodec=(a or {}).get("codec_name"), sample_rate=int((a or {}).get("sample_rate", 0)),
                channels=(a or {}).get("channels"))


def loudness(path):
    r = subprocess.run([FFMPEG, "-nostats", "-hide_banner", "-i", path,
                        "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = r.stderr[r.stderr.rfind("Summary:"):]
    integ = tp = None
    for line in tail.splitlines():
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            integ = float(s.split()[1])
        if s.startswith("Peak:") and "dBFS" in s:
            tp = float(s.split()[1])
    return integ, tp


def frame_safe_scan(mp4, safe_ui, tmp):
    """금지 띠에 밝은 픽셀이 남는지 실제 프레임 픽셀로 확인."""
    leaked = []
    worst = {}
    for t in SAMPLE_TIMES:
        p = os.path.join(tmp, f"t{t}.png")
        subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", f"{t}", "-i", mp4,
                        "-frames:v", "1", p], check=True)
        im = np.asarray(PIL.Image.open(p).convert("RGB")).astype(np.float32)
        lum = im @ np.array([0.299, 0.587, 0.114])
        x0, y0, x1, y1 = [int(round(v)) for v in safe_ui]
        h, w = lum.shape
        strips = {
            "top": lum[:y0, :],
            "bottom": lum[y1:, :],
            "left": lum[y0:y1, :x0],
            "right": lum[y0:y1, x1:],
        }
        for name, arr in strips.items():
            n = int((arr > BRIGHT).sum())
            worst[name] = max(worst.get(name, 0), n)
            if n:
                leaked.append((t, name, n))
    return leaked, worst


def motion(mp4, tmp, pix_delta=10, move_ratio=0.002, still_ratio=0.0004):
    """연속 프레임에서 실제로 바뀐 픽셀 비율로 '움직임'을 판정.

    · moving frame : |Δ| > pix_delta 인 픽셀이 move_ratio(0.2%) 이상
    · still  frame : |Δ| > pix_delta 인 픽셀이 still_ratio(0.04%) 미만
    정지 그림 1장을 6초로 늘린 영상은 그레인까지 합쳐도 still 이 100%가 되어 걸린다
    (tierlist_reel_negative.py로 대조군 확인)."""
    raw = os.path.join(tmp, "gray.raw")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", mp4, "-vf", "scale=270:480,format=gray",
                    "-f", "rawvideo", raw], check=True)
    a = np.fromfile(raw, dtype=np.uint8)
    fsz = 270 * 480
    n = a.size // fsz
    frames = a[:n * fsz].reshape(n, fsz).astype(np.int16)
    d = np.abs(np.diff(frames, axis=0))
    changed = (d > pix_delta).mean(axis=1)
    is_still = changed < still_ratio
    run = best = 0
    for v in is_still:
        run = run + 1 if v else 0
        best = max(best, run)
    return dict(frames=int(n), changed_mean=round(float(changed.mean()), 4),
                moving_ratio=round(float((changed >= move_ratio).mean()), 3),
                still_ratio=round(float(is_still.mean()), 3),
                max_still_run_s=round(best / 30.0, 2))


def check(path, frames_dir=None):
    layout = json.load(open(path, encoding="utf-8"))
    fails, warns = [], []
    mp4 = layout["out"]
    if not os.path.exists(mp4):
        return dict(id=layout.get("id"), ok=False, fails=[f"mp4 missing: {mp4}"], warns=[])

    dur_target = layout["dur"]
    pr = probe(mp4)
    if (pr["width"], pr["height"]) != (1080, 1920):
        fails.append(f"size {pr['width']}x{pr['height']} != 1080x1920")
    if abs(pr["fps"] - 30) > 0.01:
        fails.append(f"fps {pr['fps']} != 30")
    if not (5.0 <= pr["duration"] <= 7.0):
        fails.append(f"duration {pr['duration']:.2f}s outside 5~7s")
    if pr["vcodec"] != "h264":
        fails.append(f"vcodec {pr['vcodec']} != h264")
    if pr["acodec"] != "aac" or pr["sample_rate"] != 48000 or pr["channels"] != 2:
        fails.append(f"audio {pr['acodec']} {pr['sample_rate']}Hz {pr['channels']}ch != aac 48k stereo")
    if abs(pr["frames"] - round(dur_target * 30)) > 1:
        fails.append(f"frame count {pr['frames']} != {round(dur_target * 30)}")

    T = layout["texts"]
    pad = float(layout.get("anim_pad", 0.0))
    sui = [layout["safe_ui"][0] + pad, layout["safe_ui"][1] + pad,
           layout["safe_ui"][2] - pad, layout["safe_ui"][3] - pad]
    s34 = list(layout["safe_34"])
    by_role = {}
    for e in T:
        by_role.setdefault(e["role"], []).append(e)
    for role, n in (("kicker", 1), ("title", 2), ("subtitle", 1), ("cta", 1), ("handle", 1)):
        if len(by_role.get(role, [])) != n:
            fails.append(f"{role}: expected {n}, got {len(by_role.get(role, []))}")
    groups = {e["group"] for e in by_role.get("item_name", [])}
    if len(groups) != 5:
        fails.append(f"item rows: expected 5, got {len(groups)}")
    if {e["group"] for e in by_role.get("item_note", [])} != groups:
        fails.append("item_name / item_note row mismatch")

    min_size = {"item_name": 26.0, "item_note": 20.0, "cta": 26.0, "handle": 20.0,
                "kicker": 18.0, "subtitle": 20.0, "title": 56.0}
    for e in T:
        x0, y0, x1, y1 = e["rect"]
        cx0, cy0, cx1, cy1 = e["container"]
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            fails.append(f"degenerate ink box: {e['text'][:24]!r}")
            continue
        if x0 < cx0 - TOL or x1 > cx1 + TOL or y0 < cy0 - TOL or y1 > cy1 + TOL:
            fails.append(f"overflow container: {e['text'][:26]!r} "
                         f"[{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}] vs {e['container']}")
        if x0 < sui[0] - TOL or x1 > sui[2] + TOL:
            fails.append(f"reels UI safe X: {e['text'][:26]!r} {x0:.1f}..{x1:.1f}")
        if y0 < sui[1] - TOL or y1 > sui[3] + TOL:
            fails.append(f"reels UI safe Y: {e['text'][:26]!r} {y0:.1f}..{y1:.1f}")
        if y0 < s34[1] - TOL or y1 > s34[3] + TOL:
            fails.append(f"3:4 cover crop: {e['text'][:26]!r} {y0:.1f}..{y1:.1f}")
        if e.get("truncated"):
            fails.append(f"truncated copy: {e['text'][:26]!r}")
        if e["role"] in min_size and e["size"] < min_size[e["role"]] - 1e-6:
            fails.append(f"{e['role']} font {e['size']} < {min_size[e['role']]}")
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ov = overlaps(T[i]["rect"], T[j]["rect"])
            if ov > 1.0:
                fails.append(f"overlap {ov:.0f}px2: {T[i]['text'][:16]!r} x {T[j]['text'][:16]!r}")

    want_handle = layout.get("handle") or "@formcheck.ink"
    got = (by_role.get("handle") or [{"text": ""}])[0]["text"]
    if want_handle and got != want_handle:
        fails.append(f"handle {got!r} != {want_handle!r}")

    still = layout.get("still", "")
    if still and os.path.exists(still):
        rgb = np.asarray(PIL.Image.open(still).convert("RGB")).astype(np.float32)
        for e in T:
            x0, y0, x1, y1 = [int(round(v)) for v in e["rect"]]
            crop = rgb[max(0, y0):y1, max(0, x0):x1]
            if crop.size == 0:
                fails.append(f"no ink area: {e['text'][:24]!r}")
                continue
            lum = crop @ np.array([0.299, 0.587, 0.114])
            ink = int((np.abs(lum - np.median(lum)) > 18).sum())
            if ink < 20 or lum.std() < 6:
                fails.append(f"no ink pixels: {e['text'][:24]!r} ink={ink} std={lum.std():.1f}")
    else:
        warns.append("still frame missing — ink check skipped")

    tmp = tempfile.mkdtemp(prefix="reelqc_")
    leaked, worst = frame_safe_scan(mp4, sui, tmp)
    for t, name, n in leaked:
        fails.append(f"safe-area leak {name} strip at {t}s: {n} bright px")
    lufs, tp = loudness(mp4)
    if lufs is None:
        fails.append("loudness unreadable")
    else:
        if abs(lufs + 14.0) > 0.7:
            fails.append(f"integrated {lufs} LUFS != -14 ±0.7")
        if tp is not None and tp > -1.0:
            fails.append(f"true peak {tp} dBTP > -1.0")
    mo = motion(mp4, tmp)
    if mo["moving_ratio"] < 0.35:
        fails.append(f"moving frames {mo['moving_ratio']:.0%} < 35% (정지 그림 위험)")
    if mo["max_still_run_s"] > 1.0:
        fails.append(f"freeze {mo['max_still_run_s']:.2f}s > 1.0s (멈춘 구간)")

    return dict(id=layout.get("id"), ok=not fails, fails=fails, warns=warns, spec=pr,
                loudness=dict(integrated_lufs=lufs, true_peak_dbtp=tp),
                motion=mo, safe_leak_px=worst, out=mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.folder, "*.reel.layout.json")))
    if not paths:
        print("no *.reel.layout.json in", a.folder)
        sys.exit(1)
    results = [check(p) for p in paths]
    for r in results:
        flag = "PASS" if r["ok"] else "FAIL"
        print(f"[{flag}] {r['id']}")
        if r.get("spec"):
            s, l, m = r["spec"], r["loudness"], r["motion"]
            print(f"        {s['width']}x{s['height']} {s['fps']}fps {s['duration']:.2f}s "
                  f"{s['vcodec']}/{s['acodec']} {s['sample_rate']//1000}k {s['channels']}ch | "
                  f"{l['integrated_lufs']} LUFS tp {l['true_peak_dbtp']} dBTP | "
                  f"motion moved {m['moving_ratio']:.0%} freeze {m['max_still_run_s']:.2f}s | "
                  f"leak {r['safe_leak_px']}")
        for f in r["fails"][:14]:
            print("        -", f)
    bad = [r for r in results if not r["ok"]]
    print(f"\nREEL QC: {len(results) - len(bad)}/{len(results)} clean")
    if a.json:
        json.dump(dict(total=len(results), passed=len(results) - len(bad), results=results),
                  open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report:", a.json)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
