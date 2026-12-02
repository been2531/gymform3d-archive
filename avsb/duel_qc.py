"""duel_qc — A vs B 릴스 MP4의 규격·장면·레이아웃·세이프영역·음량·움직임·포즈 검사.

렌더러가 남긴 `*.duel.layout.json` 과 MP4·정착 프레임을 **같은 값으로** 대조한다.

  · 규격      : 1080×1920 · 30 fps · 11.5 s · h264 + AAC 48 kHz 스테레오 · 프레임 수 일치
  · 장면      : question(0~4.5) / pick(4.5~7.5) / reveal(7.5~11.5) — 빈틈·겹침 0,
                120 BPM(0.5초) 비트 그리드 위, 장면마다 최소 2.5초
  · 레이아웃  : 모든 잉크 박스 ⊂ 컨테이너 ⊂ 9:16 세이프 + 3:4 크롭, 겹침 0(동시 노출만),
                말줄임 0, 최소 글자 크기
  · 카피 계약 : kicker/라벨/정답 명패/이유/핸들/포즈 뱅크 수가 duels.json·pose_bank 와 일치.
                **정답 슬롯 = clean 포즈, 오답 슬롯 ≠ clean** (데이터가 곧 판정)
  · 실측 잉크 : 질문 정착 프레임에서 두 카드에 포즈 잉크가 있고, 두 카드가 실제로 다르다
  · 세이프    : 실제 프레임 픽셀에서 금지 띠(상단·하단·좌·우 아이콘 열) 밝은 픽셀 0
  · 음량      : EBU R128 통합 -14 LUFS ±0.7, 트루피크 ≤ -2.0 dBTP
  · 움직임    : 이동 프레임 ≥ 35%, 멈춘 구간 ≤ 1.0 s (정지 그림 금지)
  · 루프      : 첫·마지막 프레임 평균 휘도 < 45 (컷 없이 이어짐)

사용: python3 avsb/duel_qc.py output/avsb --queue avsb/duels.json --json output/avsb/qc.json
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pose_bank                                                    # noqa: E402
from toolpaths import find_tool                                     # noqa: E402

FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")

W, H = 1080, 1920
FPS = 30
DUR = 11.5
BPM = 120
BEAT = 60.0 / BPM
TOL = 1.5
BRIGHT = 80
LOOP_MAX_MEAN_LUM = 45.0
MIN_SIZE = {"kicker": 20.0, "bank": 16.0, "title_top": 56.0, "title_accent": 56.0,
            "chip_n": 14.0, "chip_l": 14.0, "chip_t": 12.0, "label": 20.0, "pill": 20.0,
            "reason": 22.0, "hint": 22.0, "loop": 16.0, "handle": 24.0, "pick_title": 48.0,
            "count": 90.0, "pick_pill": 20.0, "pick_or": 16.0}
REQUIRED = {
    "question": ["kicker", "bank", "title_top", "title_accent", "label", "hint", "handle",
                 "pick_pill", "pick_or"],
    "pick": ["kicker", "bank", "pick_title", "count", "label", "hint", "handle", "pick_pill"],
    "reveal": ["kicker", "bank", "title_top", "title_accent", "label", "pill", "reason", "loop",
               "handle"],
}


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


def grab_last(mp4, path, dur=None):
    """마지막 프레임. -sseof 가 빈 출력을 내는 파일(루프 이미지 등)은 -ss 로 재시도."""
    for args in (["-sseof", "-0.04"], ["-ss", str(max(0.0, (dur or 11.5) - 0.12))]):
        if os.path.exists(path):
            os.remove(path)
        subprocess.run([FFMPEG, "-y", "-v", "error", *args, "-i", mp4,
                        "-frames:v", "1", path], check=True)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
    raise RuntimeError(f"could not grab the last frame of {mp4}")


def frame_safe_scan(mp4, safe_ui, dur, tmp):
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
    if [s["key"] for s in scenes] != ["question", "pick", "reveal"]:
        fails.append(f"scenes: expected question/pick/reveal, got {[s['key'] for s in scenes]}")
        return
    if abs(scenes[0]["t0"]) > 1e-6:
        fails.append(f"scenes start {scenes[0]['t0']} != 0")
    if abs(scenes[-1]["t1"] - dur) > 1e-3:
        fails.append(f"scenes end {scenes[-1]['t1']} != dur {dur}")
    for a, b in zip(scenes, scenes[1:]):
        if abs(a["t1"] - b["t0"]) > 1e-6:
            fails.append(f"scene gap/overlap {a['key']}→{b['key']}: {a['t1']} vs {b['t0']}")
    for sc in scenes:
        if sc["t1"] - sc["t0"] < 2.5:
            fails.append(f"scene {sc['key']} only {sc['t1'] - sc['t0']:.2f}s")
        for edge, label in ((sc["t0"], "start"), (sc["t1"], "end")):
            k = edge / BEAT
            if abs(k - round(k)) * BEAT > 0.02:
                fails.append(f"scene {sc['key']} {label} {edge}s off the {BPM} BPM grid")


def check_poses(duel, fails):
    """데이터 계약: 정답 슬롯은 clean, 오답 슬롯은 결함 포즈여야 한다."""
    ans = duel.get("answer")
    if ans not in ("A", "B"):
        fails.append(f"answer {ans!r} not A/B")
        return
    slots = duel.get("slots") or {}
    if set(slots) != {"A", "B"}:
        fails.append(f"slots keys {sorted(slots)} != A,B")
        return
    for slot, spec in slots.items():
        name, variant = spec.get("pose"), spec.get("variant")
        if name not in pose_bank.POSES:
            fails.append(f"slot {slot}: unknown pose {name!r}")
            continue
        if variant not in pose_bank.variants(name):
            fails.append(f"slot {slot}: pose {name} has no variant {variant!r}")
        if not spec.get("label"):
            fails.append(f"slot {slot}: empty label")
    clean = {s for s, v in slots.items() if v.get("variant") == "clean"}
    if clean != {ans}:
        fails.append(f"answer slot must be the clean pose (answer={ans}, clean={sorted(clean)})")


def check_copy(layout, duel, fails):
    texts = layout["texts"]
    ans = duel["answer"]

    def first(scene, role):
        got = [e["text"] for e in texts if e["scene"] == scene and e["role"] == role]
        return got[0] if got else None

    for sc in ("question", "pick", "reveal"):
        if first(sc, "kicker") != duel["kicker"]:
            fails.append(f"{sc} kicker {first(sc, 'kicker')!r} != {duel['kicker']!r}")
        bank = first(sc, "bank")
        want_bank = f"POSE BANK · {layout.get('bank_n', pose_bank.pose_count())} POSES"
        if bank != want_bank:
            fails.append(f"{sc} bank {bank!r} != {want_bank!r}")
        if first(sc, "handle") != layout.get("handle", "@formcheck.ink"):
            fails.append(f"{sc} handle {first(sc, 'handle')!r} != {layout.get('handle')!r}")
        labels = sorted(e["text"] for e in texts if e["scene"] == sc and e["role"] == "label")
        want = sorted([duel["slots"]["A"]["label"], duel["slots"]["B"]["label"]])
        if labels != want:
            fails.append(f"{sc} labels {labels} != {want}")
    if first("question", "title_top") != duel["title_top"]:
        fails.append(f"title_top {first('question', 'title_top')!r} != {duel['title_top']!r}")
    if first("question", "title_accent") != duel["title_accent"]:
        fails.append("title_accent mismatch")
    if first("reveal", "pill") != f"ANSWER {ans}":
        fails.append(f"reveal pill {first('reveal', 'pill')!r} != 'ANSWER {ans}'")
    if first("reveal", "reason") != duel["reason"]:
        fails.append(f"reveal reason {first('reveal', 'reason')!r} != {duel['reason']!r}")
    if first("reveal", "title_accent") != f"IS {ans}":
        fails.append("reveal title_accent mismatch")


def check_layout(layout):
    """텍스트 잉크 박스 계약만 검사한다(MP4 없이도 돌릴 수 있어 테스트가 쓴다)."""
    fails = []
    T = layout["texts"]
    sui = list(layout["safe_ui"])
    s34 = list(layout["safe_34"])
    scenes = {s["key"]: (s["t0"], s["t1"]) for s in layout["scenes"]}
    for sc, roles in REQUIRED.items():
        got = {e["role"] for e in T if e["scene"] == sc}
        missing = [r for r in roles if r not in got]
        if missing:
            fails.append(f"scene {sc}: missing roles {missing}")

    for e in T:
        x0, y0, x1, y1 = e["rect"]
        cx0, cy0, cx1, cy1 = e["container"]
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            fails.append(f"degenerate ink box: {e['text'][:24]!r}")
            continue
        if e.get("scene") not in scenes:
            fails.append(f"unknown scene {e.get('scene')!r} for {e['text'][:20]!r}")
            continue
        w0, w1 = scenes[e["scene"]]
        if not e.get("vis") or e["vis"][0] < w0 - 1e-6 or e["vis"][1] > w1 + 1e-6:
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

    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if vis_intersect(T[i], T[j]) <= 0.05:
                continue
            ov = overlaps(T[i]["rect"], T[j]["rect"])
            if ov > 1.0:
                fails.append(f"overlap {ov:.0f}px2: {T[i]['text'][:16]!r} x {T[j]['text'][:16]!r}")
    return fails


def check_cards(layout):
    """질문 정착 프레임에서 두 카드에 포즈 잉크가 있고, A/B가 실제로 다른지."""
    fails = []
    still = (layout.get("stills") or {}).get("question")
    if not still or not os.path.exists(still):
        return fails                       # 스틸이 없으면 이 게이트는 건너뛴다(경고는 check 몫)
    rgb = np.asarray(PIL.Image.open(still).convert("RGB")).astype(np.float32)
    crops = []
    for slot in ("A", "B"):
        card = layout["cards"][slot]
        crop = rgb[int(card["y"]) + 6:int(card["y"] + card["h"]) - 6,
                   int(card["x"]) + 6:int(card["x"] + card["w"]) - 6]
        crops.append(crop)
        paper = np.array([float(v) for v in card.get("fill", [243.0, 236.0, 223.0])])
        frac = float((np.abs(crop - paper).max(axis=2) > 40).mean())
        if frac < 0.06:
            fails.append(f"card {slot}: pose ink only {frac:.1%} of card")
    h = min(cr.shape[0] for cr in crops)
    w = min(cr.shape[1] for cr in crops)
    diff = float((np.abs(crops[0][:h, :w] - crops[1][:h, :w]).max(axis=2) > 28).mean())
    if diff < 0.008:
        fails.append(f"A/B cards look identical (diff {diff:.2%}) — 대결이 성립하지 않음")
    return fails


def check(path, queue=None):
    layout = json.load(open(path, encoding="utf-8"))
    fails, warns = [], []
    mp4 = layout["out"]
    if not os.path.exists(mp4):
        return dict(id=layout.get("id"), ok=False, fails=[f"mp4 missing: {mp4}"], warns=[])

    duel = None
    if queue:
        duel = next((d for d in queue if d["id"] == layout.get("id")), None)
        if duel is None:
            fails.append(f"duel {layout.get('id')!r} not in queue")
    dur_target = float(layout["dur"])
    pr = probe(mp4)
    if (pr["width"], pr["height"]) != (W, H):
        fails.append(f"size {pr['width']}x{pr['height']} != {W}x{H}")
    if abs(pr["fps"] - FPS) > 0.01:
        fails.append(f"fps {pr['fps']} != {FPS}")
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
    if duel is not None:
        check_poses(duel, fails)
        check_copy(layout, duel, fails)

    fails.extend(check_layout(layout))

    if not (layout.get("stills") or {}).get("question"):
        warns.append("question still missing — pose ink check skipped")
    fails.extend(check_cards(layout))

    tmp = tempfile.mkdtemp(prefix=".duelqc_", dir=os.path.dirname(os.path.abspath(mp4)))
    leaked, worst = frame_safe_scan(mp4, layout["safe_ui"], dur_target, tmp)
    for t, name, n in leaked:
        fails.append(f"safe-area leak {name} strip at {t}s: {n} bright px")
    lufs, tp = loudness(mp4)
    if lufs is None:
        fails.append("loudness unreadable")
    else:
        if abs(lufs + 14.0) > 0.7:
            fails.append(f"integrated {lufs} LUFS != -14 ±0.7")
        if tp is not None and tp > -2.0:
            fails.append(f"true peak {tp} dBTP > -2.0")
    mo = motion(mp4, tmp)
    if mo["moving_ratio"] < 0.35:
        fails.append(f"moving frames {mo['moving_ratio']:.0%} < 35% (정지 그림 위험)")
    if mo["max_still_run_s"] > 1.0:
        fails.append(f"freeze {mo['max_still_run_s']:.2f}s > 1.0s (멈춘 구간)")

    loop_lum = {}
    for label, t in (("first", 0.0), ("last", None)):
        p = (os.path.join(tmp, "loop_last.png") if t is None
             else grab(mp4, t, os.path.join(tmp, f"loop_{label}.png")))
        if t is None:
            grab_last(mp4, p, dur_target)
        arr = np.asarray(PIL.Image.open(p).convert("RGB")).astype(np.float32)
        loop_lum[label] = round(float((arr @ np.array([0.299, 0.587, 0.114])).mean()), 1)
        if loop_lum[label] > LOOP_MAX_MEAN_LUM:
            fails.append(f"{label} frame too bright for loop ({loop_lum[label]})")

    shutil.rmtree(tmp, ignore_errors=True)
    return dict(id=layout.get("id"), ok=not fails, fails=fails, warns=warns, spec=pr,
                loudness=dict(integrated_lufs=lufs, true_peak_dbtp=tp), motion=mo,
                safe_leak_px=worst, loop_mean_lum=loop_lum, out=mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--json", default="")
    ap.add_argument("--queue", default=os.path.join(HERE, "duels.json"))
    a = ap.parse_args()
    queue = None
    if a.queue and os.path.exists(a.queue):
        qj = json.load(open(a.queue, encoding="utf-8"))
        queue = qj["duels"] if isinstance(qj, dict) else qj
    paths = sorted(glob.glob(os.path.join(a.folder, "*.duel.layout.json")))
    if not paths:
        print("no *.duel.layout.json in", a.folder)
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
    print(f"\nDUEL QC: {len(results) - len(bad)}/{len(results)} clean")
    if a.json:
        json.dump(dict(total=len(results), passed=len(results) - len(bad), results=results),
                  open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report:", a.json)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
