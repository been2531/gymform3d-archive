"""tierlist_reel_qc — 릴스 MP4 규격·장면·세이프영역·겹침·음량·움직임 검사.

2026-11-28 v2 계약 (6초 → 12~15초 S·F 해설 컷):

  · 규격        : 1080×1920 · 30 fps · **12~15 s** · h264 + aac 48 kHz 스테레오 · 프레임 수 일치
  · 장면        : 장면 4개(list/s/f/cta)가 0부터 dur까지 빈틈·겹침 없이 이어지고,
                  모든 경계가 120 BPM(0.5초) 비트 그리드 위 (|t/0.5 - round| ≤ 0.02)
  · 구조        : 해설 컷 2개(S·F)에 meta/tag/name/why/note 가 각각 존재
  · 레이아웃    : 모든 잉크 박스 ⊂ 컨테이너 ⊂ 9:16 세이프 + 3:4 크롭, 겹침 0(동시 노출 요소끼리만),
                  말줄임 0, 최소 크기, 핸들 = 브랜드
  · 카피        : `--queue`가 주어지면 해설 컷 이름/이유가 주제 JSON의 S 1위·F 최악·s_why·f_why와 일치
  · 실측 잉크   : 장면별 정착 프레임(_settle_*.png)에 각 박스의 잉크 픽셀 존재
  · 세이프 실측 : 실제 프레임 픽셀에서 금지 띠(상단/하단/좌/우 아이콘 열) 밝은 픽셀 0
  · 음량        : EBU R128 통합 -14 LUFS ±0.7, 트루피크 ≤ -1.0 dBTP
  · 움직임      : 이동 프레임 ≥ 35%, 멈춘 구간 ≤ 1.0 s (정지 그림 금지)
  · 루프        : 첫 프레임과 마지막 프레임이 어두워(평균 휘도 < 45) 컷 없이 이어진다

사용: python3 tierlist_reel_qc.py out/reel/ --queue tierlist/topics.json
      python3 tierlist_reel_qc.py out/reel/ --json qc.json
종료 코드: 실패 1 / 통과 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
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
DUR_MIN, DUR_MAX = 12.0, 15.0
FPS = 30
BPM = 120
BEAT = 60.0 / BPM
LOOP_MAX_MEAN_LUM = 45.0

ROLE_ELEMENTS = {"kicker": 1, "title": 2, "subtitle": 1, "hint": 1, "cta": 1, "cta_tag": 1,
                 "follow": 1, "handle": 1}
ROLE_SCENES = {"cut_meta": 2, "cut_tag": 2, "cut_name": 2, "cut_why": 2, "cut_note": 2}
MIN_SIZE = {"item_name": 26.0, "item_note": 20.0, "cta": 40.0, "handle": 24.0,
            "kicker": 18.0, "subtitle": 20.0, "title": 56.0, "hint": 20.0,
            "cta_tag": 20.0, "follow": 26.0, "cut_tag": 22.0, "cut_name": 44.0,
            "cut_why": 30.0, "cut_note": 22.0, "cut_meta": 18.0}


def overlaps(a, b):
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
            max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def vis_intersect(a, b):
    return min(a["vis"][1], b["vis"][1]) - max(a["vis"][0], b["vis"][0])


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


def grab(mp4, t, path):
    subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", f"{t}", "-i", mp4,
                    "-frames:v", "1", path], check=True)
    return path


def grab_last(mp4, path):
    subprocess.run([FFMPEG, "-y", "-v", "error", "-sseof", "-0.04", "-i", mp4,
                    "-frames:v", "1", path], check=True)
    return path


def frame_safe_scan(mp4, safe_ui, dur, tmp):
    """금지 띠에 밝은 픽셀이 남는지 실제 프레임 픽셀로 확인(0.25초 간격)."""
    leaked, worst = [], {}
    times = [round(0.25 + 0.25 * i, 2) for i in range(int((dur - 0.3) / 0.25))]
    for t in times:
        p = grab(mp4, t, os.path.join(tmp, f"t{t}.png"))
        im = np.asarray(PIL.Image.open(p).convert("RGB")).astype(np.float32)
        os.remove(p)
        lum = im @ np.array([0.299, 0.587, 0.114])
        x0, y0, x1, y1 = [int(round(v)) for v in safe_ui]
        strips = {"top": lum[:y0, :], "bottom": lum[y1:, :],
                  "left": lum[y0:y1, :x0], "right": lum[y0:y1, x1:]}
        for name, arr in strips.items():
            n = int((arr > BRIGHT).sum())
            worst[name] = max(worst.get(name, 0), n)
            if n:
                leaked.append((t, name, n))
    return leaked, worst


def motion(mp4, tmp, pix_delta=10, move_ratio=0.002, still_ratio=0.0004):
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
                max_still_run_s=round(best / FPS, 2))


def check_scenes(layout, dur, fails):
    scenes = layout.get("scenes") or []
    if len(scenes) != 4:
        fails.append(f"scenes: expected 4, got {len(scenes)}")
        return
    if abs(scenes[0]["t0"]) > 1e-6:
        fails.append(f"scenes start {scenes[0]['t0']} != 0")
    if abs(scenes[-1]["t1"] - dur) > 1e-3:
        fails.append(f"scenes end {scenes[-1]['t1']} != dur {dur}")
    for a, b in zip(scenes, scenes[1:]):
        if abs(a["t1"] - b["t0"]) > 1e-6:
            fails.append(f"scene gap/overlap {a['key']}→{b['key']}: {a['t1']} vs {b['t0']}")
    for sc in scenes:
        if sc["t1"] - sc["t0"] < 1.5:
            fails.append(f"scene {sc['key']} only {sc['t1'] - sc['t0']:.2f}s")
        for edge, label in ((sc["t0"], "start"), (sc["t1"], "end")):
            k = edge / BEAT
            if abs(k - round(k)) * BEAT > 0.02:
                fails.append(f"scene {sc['key']} {label} {edge}s off the {BPM} BPM grid")


def check(path, frames_dir=None, queue=None):
    layout = json.load(open(path, encoding="utf-8"))
    fails, warns = [], []
    mp4 = layout["out"]
    if not os.path.exists(mp4):
        return dict(id=layout.get("id"), ok=False, fails=[f"mp4 missing: {mp4}"], warns=[])

    dur_target = float(layout["dur"])
    pr = probe(mp4)
    if (pr["width"], pr["height"]) != (1080, 1920):
        fails.append(f"size {pr['width']}x{pr['height']} != 1080x1920")
    if abs(pr["fps"] - FPS) > 0.01:
        fails.append(f"fps {pr['fps']} != {FPS}")
    if not (DUR_MIN <= pr["duration"] <= DUR_MAX):
        fails.append(f"duration {pr['duration']:.2f}s outside {DUR_MIN:.0f}~{DUR_MAX:.0f}s")
    if abs(pr["duration"] - dur_target) > 0.15:
        fails.append(f"duration {pr['duration']:.2f}s != layout {dur_target:.2f}s")
    if pr["vcodec"] != "h264":
        fails.append(f"vcodec {pr['vcodec']} != h264")
    if pr["acodec"] != "aac" or pr["sample_rate"] != 48000 or pr["channels"] != 2:
        fails.append(f"audio {pr['acodec']} {pr['sample_rate']}Hz {pr['channels']}ch != aac 48k stereo")
    if abs(pr["frames"] - round(dur_target * FPS)) > 1:
        fails.append(f"frame count {pr['frames']} != {round(dur_target * FPS)}")

    audio = layout.get("audio") or {}
    if abs(float(audio.get("bpm", 0)) - BPM) > 1e-6:
        fails.append(f"bpm {audio.get('bpm')} != {BPM}")
    check_scenes(layout, dur_target, fails)

    T = layout["texts"]
    pad = float(layout.get("anim_pad", 0.0))
    sui = [layout["safe_ui"][0] + pad, layout["safe_ui"][1] + pad,
           layout["safe_ui"][2] - pad, layout["safe_ui"][3] - pad]
    s34 = list(layout["safe_34"])
    scene_windows = {s["key"]: (s["t0"], s["t1"]) for s in layout.get("scenes", [])}
    by_role, by_scene = {}, {}
    for e in T:
        by_role.setdefault(e["role"], []).append(e)
        by_scene.setdefault(e["scene"], []).append(e)

    for role, n in ROLE_ELEMENTS.items():
        if len(by_role.get(role, [])) != n:
            fails.append(f"{role}: expected {n}, got {len(by_role.get(role, []))}")
    for role, n in ROLE_SCENES.items():
        got = len({e["scene"] for e in by_role.get(role, [])})
        if got != n:
            fails.append(f"{role}: expected in {n} scenes, got {got}")
    groups_all = {e["group"] for e in by_role.get("item_name", [])}
    if len(groups_all) != 5:
        fails.append(f"item rows: expected 5, got {len(groups_all)}")
    if {e["group"] for e in by_role.get("item_note", [])} != groups_all:
        fails.append("item_name / item_note row mismatch")

    for e in T:
        x0, y0, x1, y1 = e["rect"]
        cx0, cy0, cx1, cy1 = e["container"]
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            fails.append(f"degenerate ink box: {e['text'][:24]!r}")
            continue
        if e.get("scene") not in scene_windows:
            fails.append(f"unknown scene {e.get('scene')!r} for {e['text'][:20]!r}")
            continue
        w0, w1 = scene_windows[e["scene"]]
        if not e.get("vis") or abs(e["vis"][0] - w0) > 1e-3 or abs(e["vis"][1] - w1) > 1e-3:
            fails.append(f"vis outside scene: {e['text'][:22]!r}")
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
        if e["role"] in MIN_SIZE and e["size"] < MIN_SIZE[e["role"]] - 1e-6:
            fails.append(f"{e['role']} font {e['size']} < {MIN_SIZE[e['role']]}")

    # 겹침: 화면에 동시에 떠 있는 요소끼리만 (장면이 다르면 겹쳐도 된다)
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if vis_intersect(T[i], T[j]) <= 0.05:
                continue
            ov = overlaps(T[i]["rect"], T[j]["rect"])
            if ov > 1.0:
                fails.append(f"overlap {ov:.0f}px2: {T[i]['text'][:16]!r} x {T[j]['text'][:16]!r}")

    want_handle = layout.get("handle") or "@formcheck.ink"
    got = (by_role.get("handle") or [{"text": ""}])[0]["text"]
    if want_handle and got != want_handle:
        fails.append(f"handle {got!r} != {want_handle!r}")

    # 해설 컷 카피 = 주제 JSON (같은 문자열을 렌더러·데이터·QC가 공유)
    if queue is not None:
        topic = next((t for t in queue if t.get("id") == layout.get("id")), None)
        if topic is None:
            fails.append(f"topic {layout.get('id')!r} not in queue")
        else:
            for key, grade, why_key in (("s", "S", "s_why"), ("f", "F", "f_why")):
                item = topic["items"][grade][0] if grade == "S" else topic["items"][grade][-1]
                names = " ".join(e["text"] for e in sorted(
                    (x for x in T if x["scene"] == key and x["role"] == "cut_name"),
                    key=lambda x: x["rect"][1]))
                whys = " ".join(e["text"] for e in sorted(
                    (x for x in T if x["scene"] == key and x["role"] == "cut_why"),
                    key=lambda x: x["rect"][1]))
                tags = " ".join(e["text"] for e in T if e["scene"] == key and e["role"] == "cut_tag")
                if names != item["name"]:
                    fails.append(f"{key} cut name {names!r} != {item['name']!r}")
                if whys != topic.get(why_key):
                    fails.append(f"{key} cut why {whys[:40]!r}... != {why_key}")
                if not tags.startswith(f"{grade} TIER"):
                    fails.append(f"{key} cut tag {tags!r} must start with '{grade} TIER'")

    # 장면별 정착 프레임 잉크 검사 (장면마다 화면에 있는 요소만 확인)
    stills = layout.get("stills") or {}
    for scene, els in by_scene.items():
        sp = stills.get(scene) or (stills.get("cta") if scene == "cta" else "")
        if not sp or not os.path.exists(sp):
            warns.append(f"still missing for scene {scene} — ink check skipped")
            continue
        rgb = np.asarray(PIL.Image.open(sp).convert("RGB")).astype(np.float32)
        for e in els:
            x0, y0, x1, y1 = [int(round(v)) for v in e["rect"]]
            crop = rgb[max(0, y0):y1, max(0, x0):x1]
            if crop.size == 0:
                fails.append(f"no ink area: {e['text'][:24]!r}")
                continue
            lum = crop @ np.array([0.299, 0.587, 0.114])
            ink = int((np.abs(lum - np.median(lum)) > 18).sum())
            if ink < 20 or lum.std() < 6:
                fails.append(f"no ink pixels ({scene}): {e['text'][:24]!r} "
                             f"ink={ink} std={lum.std():.1f}")

    tmp = tempfile.mkdtemp(prefix=".reelqc_", dir=os.path.dirname(os.path.abspath(mp4)))
    leaked, worst = frame_safe_scan(mp4, sui, dur_target, tmp)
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

    # 루프: 시작·끝 프레임이 어두워야 컷이 튀지 않는다
    loop_lum = {}
    for label, t in (("first", 0.0), ("last", None)):
        p = (os.path.join(tmp, "loop_last.png") if t is None
             else grab(mp4, t, os.path.join(tmp, f"loop_{label}.png")))
        if t is None:
            grab_last(mp4, p)
        arr = np.asarray(PIL.Image.open(p).convert("RGB")).astype(np.float32)
        loop_lum[label] = round(float((arr @ np.array([0.299, 0.587, 0.114])).mean()), 1)
        if loop_lum[label] > LOOP_MAX_MEAN_LUM:
            fails.append(f"{label} frame too bright for loop ({loop_lum[label]})")

    shutil.rmtree(tmp, ignore_errors=True)
    return dict(id=layout.get("id"), ok=not fails, fails=fails, warns=warns, spec=pr,
                loudness=dict(integrated_lufs=lufs, true_peak_dbtp=tp),
                motion=mo, safe_leak_px=worst, loop_mean_lum=loop_lum, out=mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--json", default="")
    ap.add_argument("--queue", default="", help="topics.json — 해설 컷 카피 대조")
    a = ap.parse_args()
    queue = None
    if a.queue:
        qj = json.load(open(a.queue, encoding="utf-8"))
        queue = qj["topics"] if isinstance(qj, dict) else qj
    paths = sorted(glob.glob(os.path.join(a.folder, "*.reel.layout.json")))
    if not paths:
        print("no *.reel.layout.json in", a.folder)
        sys.exit(1)
    results = [check(p, queue=queue) for p in paths]
    for r in results:
        flag = "PASS" if r["ok"] else "FAIL"
        print(f"[{flag}] {r['id']}")
        if r.get("spec"):
            s, l, m = r["spec"], r["loudness"], r["motion"]
            print(f"        {s['width']}x{s['height']} {s['fps']}fps {s['duration']:.2f}s "
                  f"{s['vcodec']}/{s['acodec']} {s['sample_rate']//1000}k {s['channels']}ch | "
                  f"{l['integrated_lufs']} LUFS tp {l['true_peak_dbtp']} dBTP | "
                  f"motion moved {m['moving_ratio']:.0%} freeze {m['max_still_run_s']:.2f}s | "
                  f"leak {r['safe_leak_px']} | loop {r.get('loop_mean_lum')}")
        for f in r["fails"][:16]:
            print("        -", f)
        for w in r["warns"][:4]:
            print("        ~", w)
    bad = [r for r in results if not r["ok"]]
    print(f"\nREEL QC: {len(results) - len(bad)}/{len(results)} clean")
    if a.json:
        json.dump(dict(total=len(results), passed=len(results) - len(bad), results=results),
                  open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report:", a.json)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
