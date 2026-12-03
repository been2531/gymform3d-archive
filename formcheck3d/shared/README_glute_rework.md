# 둔근 조형·웨이트 근본 수정 — Grab3D 공용 베이스 (2026-12-02)

사용자 지적(03번 v2): **"엉덩이 근육이 저리 크나? 다른데에 비해서 너무 튀어나온 느낌"**
→ 셰이프키 땜질(`glute_deform.py`, 반려)을 버리고 **메쉬 조형 + 스키닝 웨이트**를 원본 베이스에서 직접 고쳤다.
골격·손가락·관절 위치는 건드리지 않았다(54본 그대로, 둔근 밖 정점 이동 0).

## 1. 진단 (실측, `fc03/probe2.py` · `probe_w.py` · `probe_sil.py`)

| 항목 | 값 |
|---|---|
| GLUTES 마스크 | 정점 4,321 / 삼각형 7,242 / 근육 섬 27조각(전체 3,947) |
| 선 자세 둔근 후방돌출 | **14.96 cm** (z 92.1 cm, 고관절 90.5 cm) |
| 요추 뒤면 | 9.7 cm (z 106) → 선 자세 돌출 차 5.3 cm |
| 03B 둔근 후방돌출 | **23.15 cm** |
| 03B 삼각형 면적비 | 평균 **1.669** · p50 1.348 · p90 2.78 · 2배 초과 2,119개 |
| 웨이트 구조 | Hips↔UpLeg 혼합이 **z 86~102 cm(16 cm 폭)** 에 걸쳐 0.42→0.99 로 번짐 |

**핵심 분해**: 03B 후방돌출 23.15 cm 중 **20.94 cm 는 골반 강체 회전(58.3°)** 이 만든다(Kabsch 피팅).
스키닝 기여는 +2.2 cm 뿐이고, 문제는 ① **선 자세 볼륨이 그대로 들려 올라가는 것**,
② 볼기주름 띠가 '커튼'처럼 늘어나 공 아래를 매끈하게 덮는 것(면적비 5.4배 국소 피크) 두 가지다.

## 2. 수정 — `shared/glute_rework.py`

### (1) `sculpt()` — 조형 (정점 베이크, 셰이프키 아님)
둔근 뒤면을 **해부 목표 외피**까지 압입한다. 목표값은 z(높이)별 후방 y(cm):

```
z   80   82   84   86   88   90   92   94   96   98  100  102  104  106
목표 8.5  9.7 10.6 11.4 12.0 12.4 12.6 12.5 12.1 11.5 10.8 10.0  9.3  8.7
기존 −     −   12.2 13.5 14.4 14.9 15.0 14.9 14.6 14.2 13.5 12.5 11.4  9.7
```

- 남는 양 `y − 목표` 를 **softplus(0.55)** 로 부드럽게 깎아 단차 없이 수렴시킨다.
- 후방 마스크(y 3→7 cm) · z 페이드 · 좌우 마스크(|x| 6→26 cm)로 복부·허벅지·옆구리는 건드리지 않는다.
- 옆면(|x| 14→22) 1.0 cm 추가 압입, 볼기주름(z 85.5±1.8) 0.45 cm 추가 압입.
- 결과: **10,493 정점 이동 · 최대 3.92 cm · 이동 정점 평균 0.51 cm**.
- 섬 3,947개가 같은 변위장을 타므로 조각 상대 위치가 보존된다(틈·구멍 없음).

### (2) `reweight()` — 스키닝 (anchor 프로파일)
둔근 밴드의 Hips↔UpLeg 혼합을 **볼기주름 아래로 내린다**. z→대퇴(UpLeg) 비율:

```
z     78   82   85   87   90   94  100  108
anchor .95  .88  .55  .25  .10  .04  .01  0
```

- 그룹이 아니라 **공간 마스크**(z 76~104, y≥2, |x|≤22) + **feather 4 cm** 로 칠한다 →
  근육 섬 구분 없이 같은 띠가 같은 규칙을 받고, 리웨이트 경계에 변형 단차가 생기지 않는다.
- 좌우는 기존 비율(없으면 x 부호)로 나눠 LeftUpLeg/RightUpLeg 에 배분, Hips 는 나머지.
- 결과: z 87 위는 사실상 골반 고정 → 굽혀도 덩어리가 뒤로 뜨지 않고, 주름 아래만 대퇴를 따라 접힌다.

## 3. 결과 (GLUTES 마스크, 03B = 고관절 134°)

| 항목 | Before | After | 차이 |
|---|---|---|---|
| 선 자세 후방돌출 | 14.96 cm | **13.04 cm** | −1.92 (−12.8%) |
| 03B 후방돌출 | 23.15 cm | **20.76 cm** | −2.39 (−10.3%) |
| 03B 면적비 평균 | 1.669 | **1.263** | −24% |
| 03B 면적비 중앙값 / p90 | 1.348 / 2.78 | **1.104 / 2.17** | |
| 03B 2배 초과 삼각형 | 2,119 | **866** | −59% |
| 요추 뒤면(z 106) | 9.7 cm | 9.6 cm | −0.1 (사실상 불변) |
| 근육 섬 / 글루트 정점 | 3,947 / 4,321 | 동일 | 디테일 유지 |

시트: `downloads/formcheck_grab3d_glute_rework_sheet.png` (4400×3060)
- 상단 선 자세 측면 / 하단 03B 측면, 좌 Before · 우 After, 각 칸 오른쪽 골반 확대(발광).

## 4. 기각한 방법 (다시 시도하지 말 것)

| 방법 | 결과 |
|---|---|
| **후방 보정 본(GluteTuck) 18° 강체** | 후방돌출 **18.06 cm** 까지 줄지만, 둔근 섬 테두리가 표면으로 나와 **구멍/테두리**가 보인다. 26° 는 더 심함 |
| 대퇴 추종(follow) 웨이트 | 덩어리 외곽이 **버섯 림**으로 들리고 22.4 cm — 혼합이 134° 를 가로질러 표면이 뒤집힌다 |
| DQS(`use_deform_preserve_volume`) | 수치 변화 0 (LBS 와 동일) |
| 셰이프키 압축(기존 `glute_deform.py`) | 사용자 반려 — 런타임 땜질 |
| Corrective Smooth(기존) | 면적비 1.45 까지만, 실루엣 변화 없음 |

> 강체 보정 본이 수치는 가장 좋지만 **섬 테두리 노출** 때문에 탈락했다.
> 이 모델의 둔근은 닫힌 근육 섬이라 골반 피부와 다른 각도로 돌리면 테두리가 드러난다.
> 굽힘 전용 보정을 다시 하려면 **둔근 섬 테두리를 감싸는 지오메트리**(리메시)가 먼저다.

## 5. 파일

| 경로 | 내용 |
|---|---|
| `shared/glute_rework.py` | 조형·리웨이트·지표 모듈 (bpy 없이 import 가능, 파라미터 상수) |
| `shared/build_glute_rework.py` | 고정 파라미터로 작업본 생성 + 불변 검증 |
| `shared/formcheck_rig_rework.blend` | **작업본**. 원본 `formcheck_rig.blend` 는 **미수정** |
| `shared/tests/test_glute_rework.py` | 규칙 테스트 9건 (외피 단일 볼록·프로파일 단조·파라미터 sanity) |
| `fc03/exp_glute.py` · `probe2.py` · `probe_w.py` | 실험 러너·진단 스크립트 |
| `fc03/compose_glute_sheet.py` | 시트 합성 (매트 그레이 + 발광, v2 톤) |
| `fc03/_glute/fin*` | 시트용 최종 렌더 (yaw −15° 본컷, 골반 확대) |

## 6. 재현

```sh
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
# 1) 작업본 생성 (원본 보존)
cd /workspace/work/avsb/shared
/workspace/tools/blender-4.5.17-linux-x64/blender -b --factory-startup -noaudio -P build_glute_rework.py
# 2) 수치
cd /workspace/work/avsb/fc03
SRC=/workspace/work/avsb/shared/formcheck_rig_rework.blend CFG='{}' \
  /workspace/tools/blender-4.5.17-linux-x64/blender -b --factory-startup -noaudio -P exp_glute.py -- _glute/exp_final.json
# 3) 시트용 렌더 (Before = 원본, After = 작업본, 같은 CAMJSON)
BODY_TONE=matte_gray HL=0 W=1000 H=1300 CAMJSON=_glute/fin_cam_03B.json \
  /workspace/tools/blender-4.5.17-linux-x64/blender -b --factory-startup -noaudio -P render_glute.py -- _glute/fin_before_03B.png 03B -15 26
# 4) 시트 합성
python3 compose_glute_sheet.py
# 5) 테스트
python3 -m pytest /workspace/work/avsb/shared/tests -q   # 141 passed
```

## 7. 남은 한계 / 다음 단계

- 03B 후방돌출의 **85% 는 골반 강체 회전(58.3°)** 몫이다. 더 줄이려면 선 자세 볼륨을 더 깎아야 하고,
  그러면 선 자세 실루엣이 납작해진다. 지금은 선 자세 −1.92 cm 로 멈췄다.
- 굽힘 전용 보정(보정 본)은 **섬 테두리 노출** 때문에 보류. 하려면 둔근 외피 리메시가 선행돼야 한다.
- 원본 반영은 사용자 컨펌 후:
  `build_glute_rework.py` 를 `OUT=$SH/formcheck_rig.blend` 로 실행하면 된다.
- 01·02·05번 재렌더, GitHub 푸시·PR 은 하지 않았다(확인 대기).
