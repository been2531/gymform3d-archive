# formcheck.ink 04 bench_press — v2 (좌우 원판 균일 · 프레스 그립)

v1 반려 2건을 **공용 모듈 차원에서** 고친 판이다. 특정 편·좌표 예외 처리는 없다.

| 반려 | v1 증상 | v2 조치 (공용 모듈) |
|---|---|---|
| ① 좌우 원판 색이 다름 | 왼쪽(먼 쪽) 원판이 **순검정** | `equipment.Barbell.mesh_primitives` 원판 두께 **부호 버그** 수정 + `lighting` 대칭 스튜디오 |
| ② 손 파지가 이상함 | 손바닥이 바 아래를 받치지 못하고 바 **옆**에 걸침 | `grip` 프레스 그립 모드(손바닥 법선 = 위) + 손목 폄 · 손가락별 굽힘 · 엄지 모음 |

## 산출물

| 경로 | 내용 |
|---|---|
| `downloads/formcheck_04_bench_press_v2.png` | 4400×2600 검수 시트 |
| `downloads/formcheck_04_bench_press_v2_card.png` | 1080×1920 완성 카드 |
| `work/avsb/fc04/shots/` | 렌더 8장 (`s2_{A,B}` · `t2_{A,B}` · `g2_{A,B}` · `ft_B` · `h4_B`) |
| `work/avsb/fc04/_manifest_04{A,B}.jsonl` | 메시 실측·카메라·원판 사영·조명 기록 |
| `work/avsb/fc04/_tune_press.json` · `_fit_grip_mesh.json` | 그립 파라미터 스윕 · 메시 기준 손가락 굽힘 측정 |

## ① 좌우 원판 — 진짜 원인은 조명이 아니라 **음수 두께**였다

원판 프리미티브의 길이가 `x_mm[1] − x_mm[0]` 이었는데, 오른쪽 슬리브의 x 구간이 **음수 방향**
(`[-655, -710]`)이라 길이가 **−55 mm** 가 됐다. Blender 원기둥은 depth 가 음수면 법선이 뒤집혀
빛을 안쪽에서 받는다 → **그 원판만 순검정**. (v1 README 는 이것을 "키 라이트가 가려서"라고 적었다.
가림도 있었지만, 같은 재질의 두 원판이 한쪽만 검정이 된 1차 원인은 이 부호다.)

```python
length_m=abs(pl["x_mm"][1] - pl["x_mm"][0]) / 1000.0
```

그 위에 조명도 비대칭(키 560 W 가 +x 한쪽)이었으므로 `shared/lighting.py` 로 교체했다.

- **월드 앰비언트 0.0035 → 0.16** — 어떤 면도 순검정으로 떨어지지 않는다.
- **키·림을 x→−x 거울쌍**으로 세운다(기구·몸이 x 대칭이므로 조명도 대칭이어야 좌우가 같은 복사량을 받는다).
  비대칭 등은 x=0 축 위에만 둔다 → `tests/test_press_grip.py::test_studio_lights_are_mirror_symmetric`.
- 원판 재질은 **범퍼 톤**(linear 0.072)으로 낮춰 본체(마네킹)와 구분되고, 두 원판 모두 같은 회색으로 읽힌다.

**정량 QC (렌더 픽셀 실측)** — 원판 정면 원판(중심 30% 제외, 82%까지) 평균 휘도:

| | 좌(먼 쪽) | 우(가까운 쪽) | Δmean | Δmedian | 판정 |
|---|---|---|---|---|---|
| 04A | 102.65 | 105.18 | **2.53** | 5.0 | PASS |
| 04B | 102.68 | 105.20 | **2.52** | 5.0 | PASS |
| (v1) | 0 (순검정) | 245 (백색) | 245 | — | FAIL |

측정은 렌더 매니페스트의 **카메라 사영 좌표**(`lighting.project_discs`)로 하고, 픽셀 계산은
`lighting.plate_tone`(PIL) 이 한다 — Blender 내장 파이썬에는 PIL 이 없어서 렌더는 좌표만 남긴다.
남은 Δ2.5 는 가까운 원판이 먼 원판의 시야 일부를 채워 서로 반사하는 정도다(육안 구분 불가).

## ② 프레스 그립 — 손바닥이 바를 받치고, 4지·엄지가 감싼다

### 무엇이 틀렸나
v1 은 손바닥 법선 목표가 `(0, −0.4, 0.9)` **몸통 좌표**였다. 누운 자세에서 이 값은 월드로
`(0, −0.9, −0.4)` — **손바닥이 아래(발 쪽)를 향한다**. 그래서 손이 바를 받치지 못하고 위에서
걸치듯 잡았다("어떻게 들고 있는거냐"). 위치 수치(감싼 각 101.7°, 접촉 +3 mm)는 통과했기 때문에
수치만 보던 QC 로는 잡히지 않았다.

### 고친 것 (공용)
| 모듈 | 변경 |
|---|---|
| `grip.MODES` · `mode_preset()` | **press / pull 그립 모드**. press 는 손바닥 목표를 **월드 위(+z)** 로 정의하고 `root_pitch` 로 몸통 좌표에 되돌린다 — 자세가 돌아도 손바닥은 바 쪽을 향한다. pull 은 03 데드리프트 값 그대로. |
| `grip.press_checks()` | **방향 QC 4항목**: ① 손바닥 법선의 +up 성분 ≥ 0.55 ② 손목 폄 ≤ 75° ③ (바 − 손바닥점)·법선 > 0 ④ 엄지 감쌈 여유. 위치 수치가 통과해도 방향이 틀리면 FAIL. |
| `grip.anchor_local(pad_m=)` | 손바닥 연부 압착 여유. 실제 손바닥 살은 평면이 아니라, pad 0 이면 바가 메시를 8 mm 파고들었다 → **5 mm**. |
| `grip.fit_fingers()` | 손가락별 굽힘을 바 지름·손가락 길이에 맞춰 푼다. |
| `finger_rig5` | `pose_D(scale=dict)` 손가락별 스케일 · `press_grip` 프리셋(엄지 모음) |
| `prop_ik`·`pose_v4` | **변마다 다른 팔 각도**(`arm_flex_L/R`, `arm_abd_L/R`, `elbow_L/R`). 위팔 길이가 좌 281.8 / 우 286.6 mm 로 달라 공통 각도로는 두 손을 동시에 바에 올릴 수 없었다(한 손 11.4 mm 오차). |
| `eval04.apply_twist` | 손가락 본도 같이 트위스트(`bones=F5.bone_names`). D 는 armature-space **절대** 회전이라 손만 돌리면 손가락이 제자리에 남는다. |

### 값 선택 근거 (실측)
- **손목 폄 45°** — 푸시업의 거울이다(손바닥이 바닥을 누르는 각). 30/45/58/70° 스윕에서
  손바닥·up 0.58 · 감싼 각 107° · 잔차 0.07 mm 로 안정한 값.
- **pad 5 mm** — 메시 최소 반경이 14.95 mm(바 14.0)로 **0.95 mm 뜬 접촉**. pad 0 이면 8 mm 관통.
- **손가락별 굽힘** — 같은 스케일(0.92)로 굽히면 짧은 소지 끝이 바를 지나쳐 축에서 **2.2 mm**
  까지 파고들었다(모델은 "19 mm 떴다"고 잘못 봤다. 모델과 메시는 같은 손이 아니다 → 메시로 풀었다).
  `_fit_grip_mesh.json`: 소지 0.73 · 약지 1.01 · 중지 1.05 · 검지 1.10.
- **엄지** — v1 은 바에서 45 mm 떨어져 **옆으로 튀어나와** 있었다. `press_grip`(tabd 40 · 10/30/32)으로
  엄지를 바 쪽으로 모아 **메시 반경 14.9 mm(바에 닿음)**.

### 정량 QC (메시 실측, 04B 왼손/오른손)

| 항목 | v1 | v2 |
|---|---|---|
| 손-바 최소 반경 | 13.99 / 13.99 (바 14.0) | **14.95 / 14.91** |
| 관통 | 0.00 | **−0.95 (0.95 mm 뜸 — 관통 0)** |
| 접촉 정점 | 15 | **48 / 47** |
| 감싼 각도(4지 평균 / 최소) | 101.7° / 69.5° | **107.4° / 84.7°** |
| 손바닥·up | −0.02 (손바닥이 아래) | **+0.58 (바를 받친다)** |
| 손목 폄 | 0° | **45°** |
| 그립 잔차(IK) | 7.97 mm (양손 평균 절충) | **0.10 / 0.09 mm** |
| QC 게이트 | WARN (감싼 각 경고) | **PASS — 31항목 실패 0 · 경고 0** |

04A 는 의도된 FAIL(둔근 +61.0 mm, 5점 접지 수 4/5)만 남는다.

## 재현

```sh
cd /workspace/work/avsb/fc04
python3 eval04.py                      # 포즈·QC (Blender 불필요)
python3 tune_press.py                  # (선택) 그립 파라미터 스윕 — Blender
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
rm -f _cams.json
RACK=0 $BL -b --factory-startup -noaudio -P render04.py -- 04B side  shots/s2_B.png 16
FC_CAM_REUSE=1 RACK=0 $BL ... -- 04A side  shots/s2_A.png 16
RACK=1 $BL ... -- 04B three shots/t2_B.png 14 ;  FC_CAM_REUSE=1 RACK=1 $BL ... -- 04A three …
RACK=0 $BL ... -- 04B glute shots/g2_B.png 16 ;  FC_CAM_REUSE=1 RACK=0 $BL ... -- 04A glute …
RACK=0 $BL ... -- 04B feet  shots/ft_B.png 14
RACK=0 $BL ... -- 04B hand  shots/h4_B.png 18      # HAND_VIEW=axis|top|low|front
python3 compose04.py                   # 시트·카드
python3 qc_plates.py shots/s2_B.png    # 좌우 원판 휘도 QC
```

- `FC_LIGHT`(기본 `studio`) · `HAND_VIEW`(기본 `axis`) · `HIDE_PLATES`(손 1:1 에서 원판 숨김) · `HAND_ORTHO`.
- 구도 게이트: `fit_camera` 가 사영 결과를 다시 확인해 원판 테두리가 프레임을 넘으면 넓힌다(v1 은 잘렸다).
- 이 러닝 환경의 Blender 는 `work/avsb/tools/xlibs/` 를 `LD_LIBRARY_PATH` 로 붙여 쓴다.

## 테스트

```
python3 -m pytest work/avsb/shared/tests -q   →  101 passed  (기존 86 + 신규 15)
```

신규 `tests/test_press_grip.py` 15건: 원판 두께 부호·좌우 대칭 / press·pull 모드 구분 /
프레스 방향 검사가 **걸치 그립을 FAIL** / 손목 과신전 / pad 앵커 / 손가락별 스케일 dict /
`press_grip` 엄지 모음 / `fit_fingers` 경계 / 조명 거울쌍 / 사영·휘도 QC(합성 이미지).

## 남은 한계 / 확인할 것

1. **검지 2.6 mm 뜸** — 손가락이 짧아 바를 더 감을 수 없다(상한 1.10). 메시 접촉 정점 48개로 접촉은 성립.
2. **엄지 모델 vs 메시** — 모델 체인은 엄지 여유를 15 mm 로 보지만 메시는 바에 닿아 있다. 그래서 엄지
   항목은 WARN · 한계 +4 mm 로 두고 **메시 수치를 판정 근거**로 쓴다.
3. **손바닥·up 0.58** — 손목 폄 45° 의 결과(법선이 위에서 54°). 시각적으로는 바를 받치지만, 더 세우려면
   손목을 60~70° 로 펴야 하고 그러면 손목이 과신전 쪽으로 간다. 45° 를 택했다.
4. 원판 휘도 Δ2.5 는 두 원판이 서로를 비추는 잔차다(육안 구분 불가). 게이트는 Δmean·Δmedian ≤ 6.
5. ¾ 컷의 랙은 프리미티브 몇 개(업라이트·훅·베이스)만 있어 부재가 떠 보인다 — v1 과 같다. 편집 대상 아님.
6. GitHub 푸시는 보류(브리프).
