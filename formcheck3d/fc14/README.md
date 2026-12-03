# fc14 — 풀업 · 턱이 바 아래 (CHIN BELOW / OVER BAR)

`@formcheck.ink` 3D A vs B 카드 14편. 스펙은 `specs_14.json`, 렌더는 `render14.py`,
합성은 `compose14.py`.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_14_pullup.png` (4400×2600) |
| 카드 | `/workspace/downloads/formcheck_14_pullup_card.png` (1080×1920) |

## 스펙 (1차 자료)

`shared/exercise_catalog_db.json` `14 pullup_top`:

| 항목 | A CHIN BELOW BAR | B CHIN OVER BAR | 근거 |
|---|---|---|---|
| 턱–바 거리 | **−93 mm** (−120~−80) | **+37 mm** (+20~+60) | StrongLifts·NASM: 상단은 턱이 바를 넘는다 |
| 팔꿈치 굴곡 | **137°** | **153°** | 위팔·전완 사이 각(0 = 완전 신전) — 실측 |
| 어깨–바 | −234 mm | −104 mm | B 는 견갑을 내려 어깨가 130 mm 올라온다 |
| 그립 | 600 mm 오버핸드 | 같음 | 카탈로그 1.5× 견봉간 · 엄지 감아 쥠(썸리스 금지) |
| 바 | Ø32 · 2400 mm | 같음 | `equipment.PullupBar` 규격 |
| 다리·몸통·카메라 | 고정 | 고정 | 단일변수 |

측정 증명: 턱–바 거리(mm), 팔꿈치 각(°), 어깨–바 거리(mm).

## 솔버 — `solve_14.py` (Blender 불필요)

1. 몸(몸통 수직 · 무릎 굽힌 매달림)을 세워 어깨 위치를 얻고, **턱–바 거리**에서 어깨 높이를 역산한다
   (턱 = Head 본 + (−36.7 mm), 메시 실측).
2. 그 어깨에서 바 손목 목표(±300 mm · 바 아래 82 mm · 바 뒤 35 mm)까지 **2본 IK**(위팔 282 · 전완 258 mm)
   로 주관절을 풀고, `pose_v4` 의 `ua_dir`/`fa_dir`/`hand_dir`(몸통 좌표 단위벡터)로 넣는다.
3. 손은 `bar_grip`(엄지 감아 쥠) — 바(Ø32)가 손바닥과 손가락 사이에 온다.

```bash
python3 fc14/solve_14.py
DENOISE=0 blender -b --factory-startup -noaudio -P fc14/render14.py -- fc14/specs_14.json 14B three fc14/shots/14B_three.png 30 14B
python3 fc14/compose14.py
```

## 실측 (2026-12-03, 렌더 메시)

| | A CHIN BELOW | B CHIN OVER |
|---|---|---|
| 턱–바 | −92.6 mm | +37.4 mm |
| 팔꿈치 굴곡 | 137.2° | 153.2° |
| 어깨–바 | −234.1 mm | −104.1 mm |
| 발끝(바닥에서) | +785 mm | +915 mm |
| 그립 폭 | 600 mm | 600 mm |
| QC (`qc.pullup_checks`, 6항목) | PASS | PASS |

## 판단 근거 · 편차

- **카탈로그 top_elbow 120/90 은 내각·굴곡 표기가 섞여 있다.** 고정된 바·그립에서 팔꿈치 각은
  어깨–손목 거리로 정해지므로, 턱–바 거리(−100/+40)와 120/90 을 동시에 만족할 수 없다
  (팔꿈치 90° 면 어깨가 바에서 410 mm 내려가 턱이 바보다 210 mm 아래가 된다). 그래서 **턱–바
  거리를 변수로 고정**하고 팔꿈치를 실측해 적었다(137°/153°, 내각 43°/27° — 실제 풀업 상단과 같다).
- **손–봉 접촉은 참고값**: 손가락이 봉을 감싼 자세에서는 손허리 살이 축에 가까워 단순 최소거리로
  판정할 수 없다(렌더에서 손바닥이 봉에 닿는 것을 육안 확인). QC 는 턱–바·팔꿈치·그립폭·매달림·몸통.
- **hl 은 카탈로그의 Spine01/Spine02 프록시 대신 `LATS`·`BICEPS`** 를 쓴다 — 흉추 세그먼트는
  화면에서 가슴 전체를 칠해 "초록 조끼"처럼 보였다(08 카드와 같은 문제). 광배·이두가 이 동작의
  실제 주동근·협응근이라 의미도 더 정확하다.
- **컷**: `three`(3/4 상단)만 납품했다. 카탈로그의 `front_top`·`hand_closeup` 은 이번 PR 범위 밖
  (다음 편에서 봉 자산을 재사용해 추가).
