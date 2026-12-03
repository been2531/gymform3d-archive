"""compose_unify — 01~09 카드 9장을 한 판에 모아 **톤 통일**을 눈으로 검수하는 시트.

    python3 work/avsb/shared/tools/compose_unify.py
    → /workspace/downloads/formcheck_01_09_tone_unify.png
"""
import os

from PIL import Image, ImageDraw, ImageFont

S = "/workspace/work/avsb/fc03"
FB = f"{S}/NotoSansKR-Bold.otf"
FR = f"{S}/NotoSansKR-Regular.otf"
D = "/workspace/downloads"

BG = (11, 12, 14)
PANEL = (17, 19, 23)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (160, 166, 178)
DIM = (110, 118, 132)
GREEN = (86, 220, 140)
CYAN = (80, 210, 235)

CARDS = [
    ("01", "formcheck_01_squat_heels_v7_card.png", "스쿼트 · 뒤꿈치 들림", "퀵 리프트 vs 발바닥"),
    ("02", "formcheck_02_squat_knees_v2_card.png", "스쿼트 · 무릎", "무릎 안쪽 vs 2번째 발가락"),
    ("03", "formcheck_03_deadlift_setup_v2_card.png", "데드리프트 셋업", "허리 말림 vs 중립"),
    ("04", "formcheck_04_bench_press_v3_card.png", "벤치프레스", "엉덩이 뜸 vs 5점 접지"),
    ("05", "formcheck_05_overhead_press_v2_card.png", "오버헤드 프레스", "갈비 들림 vs 갈비 내림"),
    ("06", "formcheck_06_plank_v2_card.png", "플랭크", "허리 처짐 vs 일직선"),
    ("07", "formcheck_07_bent_row_card.png", "벤트오버 로우", "몸통 반동 vs 고정 힌지"),
    ("08", "formcheck_08_curl_card.png", "바벨 컬", "팔꿈치 드리프트 vs 고정"),
    ("09", "formcheck_09_rdl_card.png", "루마니안 데드리프트", "무릎 굽힘 vs 힙 힌지"),
]

W, M = 4400, 90
CW, CH = 1300, 2311          # 카드 1080×1920 비율 유지
GAP = 40
COLS = 3


def main():
    rows = (len(CARDS) + COLS - 1) // COLS
    head = 430
    H = head + 90 + rows * (CH + 96) + 150
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    fb = lambda s: ImageFont.truetype(FB, s)
    fr = lambda s: ImageFont.truetype(FR, s)

    d.text((M, 70), "formcheck.ink · 01~09 톤 통일 검수", font=fb(96), fill=WHITE)
    d.text((M, 200), "매트 그레이 rev.2 (base 0.265 · rough 0.845 · spec 0.09) · 반바지 발광 rev.2 (dye 0.15 · emit 0.18) · "
                     "상체 근육 15종 · 04/05/07 hl 교체 · 08 카메라 56°", font=fr(40), fill=GRAY)
    d.text((M, 262), "모든 카드는 같은 리그(formcheck_rig · rev.2 톤)로 다시 렌더했다. 06·09 는 앞선 판이 rev.1 이라 함께 재렌더.",
           font=fr(36), fill=DIM)
    d.text((W - M, 78), "2026-12-03", font=fb(40), fill=DIM, anchor="ra")
    d.text((W - M, 140), "pytest 242 passed · pose_catalog 35종 0문제", font=fr(34), fill=GREEN, anchor="ra")
    d.line([(M, 340), (W - M, 340)], fill=LINE, width=3)

    grid_w = COLS * CW + (COLS - 1) * GAP
    x0 = (W - grid_w) // 2
    for i, (no, fn, title, sub) in enumerate(CARDS):
        r, c = divmod(i, COLS)
        x = x0 + c * (CW + GAP)
        y = head + 90 + r * (CH + 96)
        p = os.path.join(D, fn)
        d.rounded_rectangle((x - 8, y - 8, x + CW + 8, y + CH + 8), 18, fill=PANEL, outline=LINE, width=3)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB").resize((CW, CH), Image.LANCZOS)
            cv.paste(im, (x, y))
        else:
            d.text((x + CW // 2, y + CH // 2), "missing " + fn, font=fb(34), fill=(238, 96, 80), anchor="mm")
        d.text((x + 2, y + CH + 26), "%s · %s" % (no, title), font=fb(38), fill=WHITE)
        d.text((x + 2, y + CH + 70), sub, font=fr(30), fill=DIM)

    d.text((M, H - 96), "카드 원본: downloads/formcheck_*_card.png · 렌더: work/avsb/fc0X/shots · 리그: work/avsb/shared/formcheck_rig.blend",
           font=fr(30), fill=DIM)
    out = f"{D}/formcheck_01_09_tone_unify.png"
    cv.save(out)
    print("SAVED", out, cv.size)


if __name__ == "__main__":
    main()
