"""compose_upgrade — 2026-12-03 매트 그레이 마네킹 업그레이드 검수 시트.

    python3 work/avsb/shared/tools/compose_upgrade.py
    → /workspace/downloads/formcheck_matte_gray_upgrade_sheet.png

담는 것
  ① 두부·몸통 매트 톤 (rev.1 vs rev.2 실측, 같은 카메라)
  ② 반바지 위 발광 톤 (rev.1 vs rev.2 실측, 밑단 위/아래 맞물린 쌍)
  ③ 상체 근육 11종 마스크 + 재렌더 카드(06 플랭크 CORE · 08 컬 BICEPS · 09 RDL 쇼츠 발광)
"""
import os

from PIL import Image, ImageDraw, ImageFont

SH = "/workspace/work/avsb/fc03"
FB = f"{SH}/NotoSansKR-Bold.otf"
FR = f"{SH}/NotoSansKR-Regular.otf"

BG = (11, 12, 14)
PANEL = (17, 19, 23)
PANEL2 = (21, 24, 29)
LINE = (46, 49, 58)
WHITE = (234, 237, 243)
GRAY = (160, 166, 178)
DIM = (110, 118, 132)
DIM2 = (86, 93, 106)
GREEN = (86, 220, 140)
RED = (238, 96, 80)
CYAN = (80, 210, 235)

W, M = 4400, 96
OUT = "/workspace/downloads/formcheck_matte_gray_upgrade_sheet.png"

DIAG = "/workspace/work/avsb/shared/_diag"
FC06 = "/workspace/work/avsb/fc06/shots"
FC08 = "/workspace/work/avsb/fc08/shots"
FC09 = "/workspace/work/avsb/fc09/shots"


def f(sz, bold=False):
    return ImageFont.truetype(FB if bold else FR, sz)


def text(d, xy, s, size, col=WHITE, bold=False, anchor="la", spacing=0):
    d.multiline_text(xy, s, font=f(size, bold), fill=col, anchor=anchor, spacing=spacing)


def rrect(d, box, r, fill=None, outline=None, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def put(canvas, path, box, fill_bg=PANEL, pad=12, crop=None):
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(canvas)
    d.rectangle(box, fill=fill_bg)
    if not os.path.exists(path):
        text(d, ((x0 + x1) // 2, (y0 + y1) // 2), "missing", 40, RED, True, "mm")
        return
    im = Image.open(path).convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    bw, bh = x1 - x0 - 2 * pad, y1 - y0 - 2 * pad
    sc = min(bw / im.width, bh / im.height)
    im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
    canvas.paste(im, (x0 + (x1 - x0 - im.width) // 2, y0 + (y1 - y0 - im.height) // 2))


def figure(cv, d, x, y, w, h, path, cap, num, col=GRAY, card=False, crop=None, sub=None):
    put(cv, path, (x, y, x + w, y + h), fill_bg=PANEL2 if card else PANEL, crop=crop)
    rrect(d, (x, y, x + w, y + h), 6, outline=LINE, width=2)
    text(d, (x + 10, y + 14), num, 30, DIM2, True)
    text(d, (x + 2, y + h + 20), cap, 34, col)
    if sub:
        text(d, (x + 2, y + h + 64), sub, 30, DIM2)


def chip(d, x, y, w, h, label, value, sub=None, accent=WHITE):
    rrect(d, (x, y, x + w, y + h), 8, fill=PANEL2, outline=LINE, width=2)
    d.rectangle((x + 1, y + 2, x + 6, y + h - 2), fill=accent)
    text(d, (x + 26, y + 18), label, 26, DIM)
    text(d, (x + 26, y + 52), value, 44, WHITE, True)
    if sub:
        text(d, (x + 26, y + h - 36), sub, 24, DIM2)


def main():
    H = 4180
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)

    # ---------------------------------------------------------------- 헤더
    text(d, (M, 70), "formcheck.ink · 공용 마네킹 업그레이드", 42, DIM)
    text(d, (M, 122), "매트 그레이 무표정 마네킹 · 반바지 발광 톤 · 상체 근육 11종", 104, WHITE, True)
    text(d, (M, 256),
         "두부·몸통 톤을 하나로 맞추고, 반바지 위 근육 발광을 맨살 발광과 같은 색온도·채도로 잇고, "
         "hl 프록시로 칠하던 상체 근육 11개를 char1 의 실제 버텍스 그룹으로 만들었다.", 38, GRAY)
    text(d, (W - M, 74), "2026-12-03", 42, DIM, anchor="ra")
    text(d, (W - M, 128), "shared/formcheck_rig.blend · formcheck_rig_v5.blend", 34, DIM2, anchor="ra")
    text(d, (W - M, 172), "06 플랭크 · 08 컬 · 09 RDL 재렌더", 34, DIM2, anchor="ra")
    d.line([(M, 320), (W - M, 320)], fill=LINE, width=3)

    fw, fh, gap = 800, 860, 44          # 그림 프레임(세로) — 원본이 세로에 가깝다

    # ---------------------------------------------------------------- ① 톤
    y = 360
    text(d, (M, y), "① 두부·몸통 매트 톤 — 재질은 같고, 두부에만 바디 노멀맵이 얹혀 있었다", 52, WHITE, True)
    text(d, (M, y + 66),
         "rev.1  base 0.200 · rough 0.64 · spec 0.22  (넓은 하이라이트 = 젖은 플라스틱)      →      "
         "rev.2  base 0.265 · rough 0.845 · spec 0.09  (무광 미디엄-라이트 그레이)", 38, GRAY, True)
    iy = y + 132
    TONE_CROP = (0.14, 0.0, 0.86, 0.62)
    figure(cv, d, M, iy, fw, fh, f"{DIAG}/tone_cur.png",
           "rev.1 — 두부 −11.2/255 · 목에 노멀맵 줄무늬", "BEFORE", GRAY, crop=TONE_CROP)
    figure(cv, d, M + fw + gap, iy, fw, fh, f"{DIAG}/tone_new760.png",
           "rev.2 — 두부 −7.0/255 · 줄무늬 없음 · 매트", "AFTER", WHITE, crop=TONE_CROP)

    px, py = M + 2 * (fw + gap), iy
    pw = W - M - px
    rrect(d, (px, py, W - M, py + fh), 10, fill=PANEL, outline=LINE, width=2)
    d.rectangle((px + 1, py + 2, px + 9, py + fh - 2), fill=GREEN)
    text(d, (px + 44, py + 34), "무엇이 달랐나", 42, WHITE, True)
    text(d, (px + 44, py + 104),
         "· 두부는 HBM 'Head - Planar' 라 UV 가 몸통과 다르다.\n"
         "  몸통 근육 노멀맵(tex_0_rig_normal)이 그대로 얹혀 목·턱에\n"
         "  줄무늬 음영이 졌다 — 두부가 어둡게 읽힌 원인.\n"
         "· mannequin_gear.head_body_material() 이 노멀맵만 뺀 clay_head 를\n"
         "  만들어 두부에만 쓰고, body_material 이 clay·clay_head 를 같은\n"
         "  값으로 칠한다(base·rough·spec 동일).\n"
         "· 비니 라벨·스티치는 복장 재질(pro_*)이라 바디 톤에서 제외된다\n"
         "  — rev.1 은 이 둘을 회색으로 칠하던 버그가 있었다.\n"
         "· 측정  shared/_diag/tone_probe.py · 760² · 24 samples · 스튜디오 조명",
         33, GRAY, spacing=16)
    cx = px + pw // 2 + 30
    chip(d, cx, py + 104, pw // 2 - 70, 146, "rev.1  두부 / 흉부", "0.604 / 0.648", "차 −11.2/255", RED)
    chip(d, cx, py + 266, pw // 2 - 70, 146, "rev.2  두부 / 흉부", "0.643 / 0.670", "차 −7.0/255", GREEN)
    chip(d, cx, py + 428, pw // 2 - 70, 146, "rev.2  재질", "rough 0.845", "spec 0.09 · base 0.265", CYAN)
    text(d, (cx, py + 594), "남은 −7/255 는 재질이 아니라 형상 차이다\n(매끈한 두부가 빛을 덜 받는 각).",
         30, DIM)

    # ---------------------------------------------------------------- ② 발광
    y = iy + fh + 150
    text(d, (M, y), "② 반바지 위 근육 발광 — 맨살과 같은 색온도·채도로 잇는다", 52, WHITE, True)
    text(d, (M, y + 66),
         "반바지 밑단 바로 위(원단)와 바로 아래(맨살)를 맞물린 햄스트링 쌍으로, 같은 렌더 안에서 쟀다. "
         "비활성 원단은 차콜 그대로.", 38, GRAY)
    iy2 = y + 132
    GLOW_CROP = (0.22, 0.24, 0.88, 0.92)
    figure(cv, d, M, iy2, fw, fh, f"{DIAG}/glow_e6.png",
           "rev.1 — dye 0.30 · emit 0.35 → 1.285× · 채도 0.676×", "BEFORE", GRAY, crop=GLOW_CROP)
    figure(cv, d, M + fw + gap, iy2, fw, fh, f"{DIAG}/glow_final.png",
           "rev.2 — dye 0.15 · emit 0.18 → 0.890× · 채도 0.993×", "AFTER", WHITE,
           crop=GLOW_CROP)
    rrect(d, (px, iy2, W - M, iy2 + fh), 10, fill=PANEL, outline=LINE, width=2)
    d.rectangle((px + 1, iy2 + 2, px + 9, iy2 + fh - 2), fill=GREEN)
    text(d, (px + 44, iy2 + 34), "원단은 차콜, 근육만 비친다", 42, WHITE, True)
    text(d, (px + 44, iy2 + 104),
         "· 비활성 원단은 차콜 매트 그대로(측정 sRGB 0.279).\n"
         "· 활성 영역만 원단 아래에서 발광이 투과한다 —\n"
         "  염색(dye)은 낮게, 발광(emit)은 원단 세기의 일부만.\n"
         "· 시인(Sheen)·스펙큘러를 낮춰 흰 하이라이트가 초록 위에\n"
         "  앉아 민트로 뜨던 것을 없앴다.\n"
         "· 쇼츠 재질은 sync_gear_hl 이 매 렌더에서 현재 값으로 다시\n"
         "  만든다(구워진 옛 값으로 남던 문제).\n"
         "· 측정  shared/_diag/glow_probe.py · 700² · 20 samples · 뒤 3/4",
         33, GRAY, spacing=16)
    chip(d, cx, iy2 + 104, pw // 2 - 70, 146, "원단 / 맨살  밝기", "1.285× → 0.890×", "rev.1 → rev.2", RED)
    chip(d, cx, iy2 + 266, pw // 2 - 70, 146, "원단 / 맨살  채도", "0.676× → 0.993×", "rev.1 → rev.2", GREEN)
    chip(d, cx, iy2 + 428, pw // 2 - 70, 146, "색상차", "4.2° → 6.5°", "같은 초록 계열", CYAN)
    text(d, (cx, iy2 + 594), "0.89× 는 원단이 빛을 조금 먹는 만큼이다\n(맨살보다 살짝 어두운 것이 자연스러운 투과).",
         30, DIM)

    # ---------------------------------------------------------------- ③ 근육
    y = iy2 + fh + 150
    text(d, (M, y), "③ 상체 근육 11종 — hl 프록시(상완 전체 · 견갑 피부)를 실제 근육면으로", 52, WHITE, True)
    text(d, (M, y + 66),
         "shared/tools/build_upper_muscles.py — 본 위치로 만든 국소 좌표계 + 메시 페더(경계 1~2 cm). "
         "좌우 공용 이름(CORE·GLUTES 와 같은 규약).", 38, GRAY)
    imgs = [
        (f"{DIAG}/mc_front2.png", "정면 — 전면 삼각(R) · 이두(G) · 삼두(B)", "01", False),
        (f"{DIAG}/mc_back2.png", "배면 — 승모(R) · 광배(G)", "02", False),
        (f"{FC06}/s06B_v2.png", "06 플랭크 B — CORE 정상 점등", "03", True),
        (f"{FC08}/t08B_top.png", "08 컬 B — BICEPS 단독 점등", "04", True),
        (f"{FC09}/t09B_bottom.png", "09 RDL B — 둔근·햄스트링 + 쇼츠 투과", "05", True),
    ]
    iy3, ih3 = y + 136, 900
    iw3 = (W - 2 * M - 4 * 36) // 5
    for i, (p, cap, num, is_card) in enumerate(imgs):
        x = M + i * (iw3 + 36)
        figure(cv, d, x, iy3, iw3, ih3, p, cap, num, WHITE if is_card else GRAY, card=is_card)

    gy = iy3 + ih3 + 96
    text(d, (M, gy), "추가된 버텍스 그룹 11", 40, WHITE, True)
    names = ["PECS_STERNAL", "PECS_CLAVICULAR", "LATS", "DELT_ANT", "DELT_LAT", "DELT_POST",
             "TRICEPS", "BICEPS", "TRAPS_UPPER", "TRAPS_MID_LOW", "GLUTE_MED"]
    x = M
    for n in names:
        wdt = d.textlength(n, font=f(32, True)) + 40
        rrect(d, (x, gy + 54, x + wdt, gy + 110), 8, fill=PANEL, outline=LINE, width=2)
        text(d, (x + 20, gy + 82), n, 32, CYAN, True, anchor="lm")
        x += wdt + 14
    text(d, (M, gy + 146),
         "char1 버텍스 그룹 78 → 89.  CORE 는 복직근 하부까지 합집합 확장(fc05 의 늑골 벌어짐 점등은 그대로).  "
         "남은 미구현 4종(FOREARM_FLEX·RHOMBOIDS·SERRATUS·ROTATOR_CUFF)은 세부 표현용.", 34, DIM)
    text(d, (M, gy + 198),
         "함께 고친 것 — fc06 specs_06.json 의 없는 그룹 RECTUS_ABDOMINIS → CORE (점등이 조용히 무시되던 결함) · "
         "com_validator.SUPPORT_MODES 에 hang 모드 추가(14·15 풀업·친업 준비).", 34, DIM)

    d.line([(M, H - 132), (W - M, H - 132)], fill=LINE, width=3)
    text(d, (M, H - 98), "formcheck.ink · 공용 마네킹 업그레이드 시트", 30, DIM2)
    text(d, (W - M, H - 98),
         "렌더  CPU Cycles · AgX Medium High Contrast · exposure −0.35 · studio lighting", 30, DIM2,
         anchor="ra")

    cv.save(OUT)
    print("SAVED", OUT, cv.size)


if __name__ == "__main__":
    main()
