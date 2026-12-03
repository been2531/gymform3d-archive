# fc13 — 카프 레이즈 · 가동범위 부족 (PARTIAL ROM / FULL ROM)

`@formcheck.ink` 3D A vs B 카드 13편. 스펙은 `specs_13.json`, 렌더는 `render13.py`,
합성은 `compose13.py`.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_13_calf_raise.png` (4400×2600) |
| 카드 | `/workspace/downloads/formcheck_13_calf_raise_card.png` (1080×1920) |

## 스펙 (1차 자료)

`shared/exercise_catalog_db.json` `13 calf_raise`:

| 항목 | A PARTIAL ROM | B FULL ROM | 근거 |
|---|---|---|---|
| 발목 폄 | **4.0°** (4~8) | **40.6°** (38~45) | Physiopedia MMT plantarflexion 40° 안팎이 정상 가동범위 |
| 뒤꿈치 여유 | **+12 mm** | **+65 mm** | 렌더 메시 실측(발뒤꿈치 살 최저점) |
| 무릎 굴곡 | 4.0° | 4.0° | 고정(비복근 카프 레이즈) |
| 몸통 | 1.2° | 1.2° | 고정(반동 없음) |
| 발 위치·스탠스·카메라 | 고정 | 고정 | 단일변수 |

측정 증명: 발목 폄 각(°), 뒤꿈치 여유(mm), 발끝 접지(mm).

## 솔버 — `solve_13.py` (Blender 불필요)

- `LegGeometry.level_feet` 로 좌·우 정강이 길이차(12.6 mm)를 보정한 뒤 `skeleton.ground` 로
  발바닥 sole 최저점을 z=0 에 앉힌다. 몸은 서 있고 **발목만 폄다** — 발가락(toe=0)은 서 있는
  자세 그대로 바닥에 평평하다.
- 발목 폄 A 5.0 / B 41.5 를 넣으면 실측(좌·우 평균)이 **4.0° / 40.6°** 로 나온다(`level_feet`
  이 오른발목을 2° 더 플랜트플렉스 하므로 평균이 −1° 된다 — 실측값을 카드에 적는다).

```bash
python3 fc13/solve_13.py
python3 fc13/compose13.py
blender -b --factory-startup -noaudio -P fc13/render13.py -- fc13/specs_13.json 13A side fc13/shots/13A_side.png 26 13A
blender ... 13B side ... / 13A foot ... / 13B foot ...
```

## 실측 (2026-12-03, 렌더 메시)

| | A PARTIAL ROM | B FULL ROM |
|---|---|---|
| 발목 폄 | 4.0° | 40.6° |
| 뒤꿈치 여유 | +11.6 mm | +65.0 mm |
| 발끝 접지 | +2.1 mm | +2.0 mm |
| 발허리 높이(참고) | +3.8 mm | +3.6 mm |
| QC (`qc.calf_checks`, 7항목) | PASS | PASS |

## 판단 근거 · 편차

- **뒤꿈치 여유의 정의**: 발뒤꿈치 살의 최저점 z(발이 땅에서 뜬 높이). 종전 sole 선 모델은
  뒤꿈치 **뒤 모서리**를 재 41.5° 에서 111 mm 가 나왔는데, 실제 '뒤꿈치 들림'은 **아래 여유**다.
  메시로 재면 65 mm 이고 이는 카탈로그의 B 50~70 mm 와 같은 정의·같은 값이다.
- **카탈로그 heel 60 mm 는 레거시 모델값**이며 위 정의와 우연히 일치한다. A 의 heel 8~14 mm 도
  메시 11.6 mm 로 맞는다.
- **CoM 은 참고값**: 이 리그의 CoM 은 발목 **뒤 10 mm**(실제 인체는 앞 40 mm)라 forefoot 지지면
  에서 수치상 뒤로 나온다(−15~−65 mm). 판정은 발목 폄·뒤꿈치·접지로 하고 시트에 그렇게 적었다.
  (fc01 이 같은 보정을 `com_ap_mm` 으로 이미 쓰고 있다.)
- **발허리는 뜬다**: 발끝 sole 로 딛는 자세라 중족골 머리는 3.6~3.8 mm 위다 — Seedman
  "weight on the tips and base of the toes" 와 같은 그림.
