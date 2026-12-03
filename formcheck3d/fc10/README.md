# fc10 — 런지 · 앞 무릎 앞쏠림 (KNEE PAST TOES / STACKED KNEE)

`@formcheck.ink` 3D A vs B 카드 10편. 스펙은 `specs_10.json`, 렌더는 `render10.py`,
합성은 `compose10.py` 하나로 끝난다.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_10_lunge.png` (4400×2600) |
| 카드 | `/workspace/downloads/formcheck_10_lunge_card.png` (1080×1920) |

## 스펙 (1차 자료)

`shared/exercise_catalog_db.json` `10 lunge_step`:

| 항목 | A KNEE PAST TOES | B STACKED KNEE | 근거 |
|---|---|---|---|
| 앞 정강이 기울기 | **31.5°** (28~35) | **2.5°** (0~5) | NSCA·ACE: 앞 무릎은 발목 바로 위, 정강이 수직 |
| 앞 무릎 굴곡 | 90° (85~95) | 90° | 같은 깊이를 유지하는 고정 변수 |
| 몸통 기울기 | 5° | 5° | 고정 |
| 보폭·발·카메라 | 고정 | 고정 | 단일변수 |

측정 증명: 앞 정강이 기울기, 무릎-발끝 오프셋(mm), 앞 무릎 굴곡.

## 포즈 — 각도를 저작하지 않고 의도만 적는다

`pose_v4` 스펙(도)으로 스플릿 스탠스를 만든다.

- **앞다리(Left)**: `hip_L` = 넙다리 앞기울기, `shin_L` = 앞 정강이 기울기.
  무릎 굴곡은 `180 − shin − hip` 로 풀린다(B: 88/2 → 90°, A: 60/31.5 → 91°).
- **뒷다리(Right)**: `hip_R`(뒤로 −) · `shin_R` — **뒤발 발끝이 앞발과 같은 지면에 닿도록**
  A·B 각각 맞췄다(A 78° / B 88°, 뒤 무릎 66° / 76°). 앞 정강이만 변수로 남기기 위한 보정이며
  시트 하단에 그 사실을 적는다.
- **지면 기준**: `floor_ref: "front_foot"` — 바닥을 앞발 바닥으로 잡아 A/B가 같은 지면에 선다.
- **A 발 위치 정렬**: `_shift` 로 몸 전체를 180 mm 뒤로 밀어 앞발 위치를 B와 맞춘다.

## 렌더

```bash
export LD_LIBRARY_PATH=/workspace/tools/lib/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
B=/workspace/tools/blender-4.5.17-linux-x64/blender
$B -b --factory-startup -noaudio -P fc10/render10.py -- fc10/specs_10.json 10A side  fc10/shots/10A_side.png  40 10B
$B -b --factory-startup -noaudio -P fc10/render10.py -- fc10/specs_10.json 10B side  fc10/shots/10B_side.png  40 10B
$B -b --factory-startup -noaudio -P fc10/render10.py -- fc10/specs_10.json 10A knee  fc10/shots/10A_knee.png  32 10A
$B -b --factory-startup -noaudio -P fc10/render10.py -- fc10/specs_10.json 10B knee  fc10/shots/10B_knee.png  32 10B
python3 fc10/compose10.py
```

tag: `side | three | front | knee | hand` · 6번째 인자 `frame_variant` 로 A/B 카메라를 고정한다.

## 실측 (2026-12-03)

| | A | B |
|---|---|---|
| 앞 정강이 기울기 | +31.5° | +2.0° |
| 무릎–발끝 오프셋 | **+108 mm**(무릎이 앞) | **−87 mm**(무릎이 뒤) |
| 앞 무릎 굴곡 | 91.2° | 89.7° |
| 뒤 무릎 굴곡 | 66.0° | 75.8° |
| 접지 (좌·우 메시) | 0.0 · 30.2 mm | 0.0 · 30.2 mm |

두 편 오프셋 차이 **195 mm** 가 이 편의 단일 변수 크기다.
