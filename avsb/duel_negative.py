"""duel_negative — 음성 대조군: 일부러 깨뜨린 릴스가 **반드시 FAIL** 인지 확인한다.

게이트가 "고장을 실제로 잡는가"를 스스로 증명하는 장치다(통과만 확인하면 게이트가
아무것도 안 봐도 통과할 수 있다).

  · static     : 한 프레임을 11.5초 고정 → 움직임/정지 게이트가 FAIL
  · noanswer   : 정답 명패·이유를 뺀 레이아웃 → 구조/카피 계약이 FAIL
  · identical  : A·B 가 같은 포즈 → '카드가 같다' + '정답 슬롯 ≠ clean' 이 FAIL

사용:
  python3 avsb/duel_negative.py --mode static --from output/avsb/avsb_squat_heels.mp4
  python3 avsb/duel_negative.py --mode noanswer --out output/avsb_negative
  python3 avsb/duel_negative.py --mode identical --out output/avsb_negative
  python3 avsb/duel_negative.py --all --out output/avsb_negative
종료 코드: 모든 대조군이 기대대로 FAIL 하면 0, 아니면 1.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import duel_qc                                                # noqa: E402
import pose_bank                                              # noqa: E402
import render_duel as R                                       # noqa: E402


def bake_layout(plan, duel, out_mp4, workdir):
    """레이아웃만 다르게 만든 렌더(그리기는 같은 함수) — 정지 1프레임으로도 충분."""
    os.makedirs(workdir, exist_ok=True)
    stem = os.path.splitext(out_mp4)[0]
    import numpy as np
    import skia
    st, sr = R.synth(R.DUR)
    st, integ, tp, aac_tp, ceiling = R.master_for_aac(st, sr, workdir)
    norm = R.write_wav(stem + ".norm.wav", st, sr)
    nframes = int(round(R.DUR * R.FPS))
    cmd = [R.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{R.W}x{R.H}", "-r", str(R.FPS), "-i", "-", "-i", norm,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    surf = skia.Surface(R.W, R.H)
    grain = R.L.grain_frames(11, 12)
    for i in range(nframes):
        t = i / R.FPS
        c = surf.getCanvas()
        c.clear(skia.Color(8, 8, 9))
        R.draw_frame(c, plan, t)
        rgb = np.clip(R.L.snapshot_rgb(surf).astype(np.int16) + grain[i % len(grain)],
                      0, 255).astype(np.uint8)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("encode failed")
    stills = {k: R.render_still(plan, tv, f"{stem}_settle_{k}.png")
              for k, tv in {"question": 3.95, "pick": 6.20, "reveal": 10.35}.items()}
    pose_info = {slot: dict(pose=c["pose"], variant=c["variant"], label=c["label"])
                 for slot, c in plan.cards.items()}
    layout = plan.to_json(out_mp4, stills,
                          dict(codec="aac", lufs_target=-14.0, mastered_lufs=integ,
                               mastered_tp=tp, aac_true_peak=aac_tp,
                               limiter_ceiling_db=ceiling, bpm=R.BPM, beat_s=R.BEAT),
                          pose_info)
    with open(stem + ".duel.layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    try:
        os.remove(norm)
    except OSError:
        pass
    return layout


def make_static(src_mp4, out_mp4):
    """한 프레임을 11.5초 고정한 mp4 (오디오는 원본 그대로)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)) or ".", exist_ok=True)
    frame = out_mp4 + ".frame.png"
    subprocess.run([R.FFMPEG, "-y", "-v", "error", "-ss", "6.0", "-i", src_mp4,
                    "-frames:v", "1", frame], check=True)
    subprocess.run([R.FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", frame,
                    "-i", src_mp4, "-map", "0:v", "-map", "1:a",
                    "-t", str(R.DUR), "-r", str(R.FPS),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-shortest", out_mp4], check=True)
    os.remove(frame)
    return out_mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="static", choices=["static", "noanswer", "identical"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--from", dest="src", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "output", "avsb_negative"))
    a = ap.parse_args()

    data = R.load_duels()
    duel0 = data["duels"][0]
    bank_n = pose_bank.pose_count()
    modes = ["static", "noanswer", "identical"] if a.all else [a.mode]
    os.makedirs(a.out, exist_ok=True)
    rows, ok = [], True
    for mode in modes:
        if mode == "static":
            src = a.src or os.path.join(HERE, "..", "output", "avsb", "avsb_squat_heels.mp4")
            if not os.path.exists(src):
                print(f"SKIP static: source mp4 missing ({src}) — render one first")
                continue
            mp4 = os.path.join(a.out, "negative_static.mp4")
            make_static(src, mp4)
            # 레이아웃은 원본 것을 그대로 복사(내용은 정상, 그림만 멈춤)
            src_layout = os.path.splitext(src)[0] + ".duel.layout.json"
            layout = json.load(open(src_layout, encoding="utf-8"))
            stills = {}
            for k, p in (layout.get("stills") or {}).items():
                stills[k] = p
            layout.update(out=mp4, stills=stills)
            lp = os.path.splitext(mp4)[0] + ".duel.layout.json"
            json.dump(layout, open(lp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        elif mode == "noanswer":
            duel = json.loads(json.dumps(duel0))
            plan = R.build_plan(duel, data["handle"], bank_n, drop_answer=True)
            mp4 = os.path.join(a.out, "negative_noanswer.mp4")
            bake_layout(plan, duel, mp4, a.out)
            lp = os.path.splitext(mp4)[0] + ".duel.layout.json"
        else:  # identical
            duel = json.loads(json.dumps(duel0))
            duel["slots"]["A"] = dict(duel["slots"]["B"])
            plan = R.build_plan(duel, data["handle"], bank_n)
            mp4 = os.path.join(a.out, "negative_identical.mp4")
            bake_layout(plan, duel, mp4, a.out)
            lp = os.path.splitext(mp4)[0] + ".duel.layout.json"

        q = duel_qc.check(lp, queue=[duel0] if mode == "static" else [duel0])
        # identical 대조군은 큐의 데이터와 다른 레이아웃을 일부러 쓴다 → 카드 동일성으로 걸린다
        failed = not q["ok"]
        ok = ok and failed
        print(f"[{'OK' if failed else 'BAD'}] control={mode} — "
              f"{'FAIL as expected' if failed else 'PASSED (gate missed it!)'}")
        for f in q["fails"][:6]:
            print("      -", f)
        rows.append(dict(mode=mode, failed=failed, fails=q["fails"][:10]))
    print("\nNEGATIVE CONTROLS:", "all flagged" if ok else "SOME CONTROLS SLIPPED THROUGH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
