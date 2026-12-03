# fc14 — 풀업 · 턱이 바 아래 (CHIN BELOW / OVER BAR)

`@formcheck.ink` 3D A vs B 카드 14편. 스펙은 `specs_14.json`, 렌더는 `render14.py`,
합성은 `compose14.py`.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_14_pullup.png` (4400×2350) |
| 카드 | `/workspace/downloads/formcheck_14_pullup_card.png` (1080×1920) |

## 스펙 (1차 자료)

`shared/exercise_catalog_db.json` `14 pullup_top`:

| 항목 | A CHIN BELOW BAR | B CHIN OVER BAR | 근거 |
|---|---|---|---|
| 턱–바 거리 | **−93 mm** (−120~−80) | **+37 mm** (+20~+60) | StrongLifts·NASM: 상단은 턱이 바를 넘는다 |
| 팔꿈치 굴곡 | **138°** | **150°** | 위팔·전완 사이 각(0 = 완전 신전) — 실측 |
| 어깨–바 | −234 mm | −104 mm | B 는 견갑을 내려 어깨가 130 mm 올라온다 |
| 그립 | 600 mm 오버핸드 | 같음 | 카탈로그 1.5× 견봉간 · 엄지 감아 쥠(썸리스 금지) |
| 바 | Ø32 · 2400 mm | 같음 | `equipment.PullupBar` 규격 · 월드 y=0(몸 앞) |
| 다리·몸통·카메라 | 고정 | 고정 | 단일변수 |

측정 증명: 턱–바 거리(mm), 팔꿈치 각(°), 어깨–바 거리(mm), 손–봉 접촉(mm), 바–얼굴 여유(mm).

## v2 (2026-12-03) — 바가 먼저, 손이 거기 붙는다

v1 은 손목 목표를 손으로 찍고(`GRIP_X, +35, −82`) 손 회전도 고정값으로 넣었다. 그 결과

1. **바가 몸통 y=0 을 지나 얼굴을 관통**했다(렌더 메시 기준 머리 정점이 바 속 −19 mm).
2. **손이 바를 쥐지 못했다** — 손바닥이 뒤로 꺾이고 손가락이 허공에 떴다.
3. 카메라가 상단 클로즈업(가슴 위)이라 이 동작의 타겟인 **광배가 화면 아래로 잘렸다**.

v2 는 공용 `shared/grip.py` 규칙대로 **바가 먼저 있고 손이 거기 붙는** 순서로 다시 풀었다.

1. 바를 월드 `y=0`(몸 앞)에 세우고 **몸을 120 mm 뒤로**(`BODY_Y`) 물린다 — 바–얼굴 여유
   −19 mm(관통) → **+110 mm**(A) / +91 mm(B).
2. 손 회전(hand_dir `(0,−0.25,1)` · palm 앞)이 정하는 그립 앵커 `GR.anchor_world` 가
   바 축(±300 mm)에 오도록 **손목을 역산**하고, 그 손목까지 2본 IK 로 위팔·전완을 푼다.
   손목 오차 **0.00 mm**(좌·우 팔 길이가 5 mm 달라 `ua_dir_L/R`·`fa_dir_L/R` 로 변마다 푼다).
3. 손가락 굽힘은 봉 지름에서(`grip.scale_for`) 시작해 **메시 손가락이 봉에 닿는 값**으로
   손가락마다 따로 맞췄다 — `probe_hand14.py` 이분 탐색: index 1.078 · middle 0.978 ·
   ring 1.038 · pinky 0.686 · thumb 0.92. 공통 1.05 는 중지·소지가 봉을 4~10 mm 파고들었다.
4. 카메라를 **3/4 후면 전신**(yaw −46° · pitch 3°)으로 바꿔 골반~머리~바와 광배·이두
   발광, 그립이 한 화면에 들어온다. 두 변형은 **같은 카메라**로 찍는다(단일변수).

`solve_14.py` → `render14.py` → `compose14.py` 순서. 렌더 태그는 `three`(3/4 후면 전신) ·
`grip`(손–봉 띠) · `side`(턱–바 측면 검수) · `front` · `hand`.

```bash
python3 fc14/solve_14.py
DENOISE=1 CAM_YAW=-46 CAM_PITCH=3 blender -b --factory-startup -noaudio -P fc14/render14.py -- \
    fc14/specs_14.json 14A three fc14/shots/14A_three.png 40 14A
DENOISE=1 CAM_YAW=-46 CAM_PITCH=3 blender -b --factory-startup -noaudio -P fc14/render14.py -- \
    fc14/specs_14.json 14B three fc14/shots/14B_three.png 40 14B
DENOISE=1 CAM_YAW=-24 CAM_PITCH=12 blender -b --factory-startup -noaudio -P fc14/render14.py -- \
    fc14/specs_14.json 14B grip fc14/shots/14B_grip.png 48 14B
python3 fc14/compose14.py
```

## 실측 (2026-12-03, 렌더 메시)

| | A CHIN BELOW | B CHIN OVER |
|---|---|---|
| 턱–바 | −93.0 mm | +37.0 mm |
| 팔꿈치 굴곡 | 137.7° | 150.0° |
| 어깨–바 | −234.5 mm | −104.5 mm |
| 발끝(바닥에서) | +785 mm | +915 mm |
| 그립 폭 | 600 mm | 600 mm |
| 손–봉 접촉(메시) | −0.3 mm | −0.3 mm |
| 손–봉 관통(메시) | 1.0 mm | 1.0 mm |
| 바–얼굴 여유(메시) | +110.1 mm | +91.3 mm |
| QC (`qc.pullup_checks` + 그립/얼굴 3항목 = 9항목) | PASS | PASS |

손–봉 관통 1.0 mm 는 오른손 손바닥 살이 봉에 눌린 값(왼손 0.0). 판정 한계 3 mm 이내.

## 판단 근거 · 편차

- **카탈로그 top_elbow 120/90 은 내각·굴곡 표기가 섞여 있다.** 고정된 바·그립에서 팔꿈치 각은
  어깨–손목 거리로 정해지므로, 턱–바 거리(−100/+40)와 120/90 을 동시에 만족할 수 없다
  (팔꿈치 90° 면 어깨가 바에서 410 mm 내려가 턱이 바보다 210 mm 아래가 된다). 그래서 **턱–바
  거리를 변수로 고정**하고 팔꿈치를 실측해 적었다(138°/150°).
- **그립 앵커에는 pad 10 mm 를 준다** — 메시 손바닥 연부가 모델 손바닥면보다 ~10 mm 두껍다
  (04 실측 규칙). pad 0 이면 렌더 메시 손이 봉을 9.6 mm 파고든다.
- **감싼 각 한계는 봉 지름을 탄다** — 공용 표 100° 는 Ø28 실측(107°) 기준이고, Ø32 는 같은
  손가락 길이로 감는 각이 작다. 이 편은 94°(4지 평균 99.4° · 최소 69.9°)로 판정한다.
- **손–봉 접촉은 메시로 판정한다.** 모델 손가락은 봉 표면에서 낙관적이라(qc 주석) `grip.gate`
  수치는 참고값이고, 실패 판정은 렌더 메시의 손–봉 접촉/관통·바–얼굴 여유가 맡는다.
- **hl 은 `LATS`·`BICEPS`** — 광배·이두가 이 동작의 실제 주동근·협응근이다. 그래서 카메라를
  후면 3/4 로 잡았다(정면 3/4 에서는 광배 발광이 실루엣에만 걸린다).
- **턱–바 측정 기준**: 머리 버텍스(Head 그룹) 최저점 z − 바 축 z. `CHIN_OFFSET` 은 메시 실측
  −34.3 mm(종전 −36.7 은 2.4 mm 낮았다).
