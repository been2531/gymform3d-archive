# formcheck 06 plank — **v2** (HIP SAG vs STRAIGHT LINE, 2026-12-02)

`shared/exercise_biomechanics_standard.json` 의 06(플랭크) 스펙 구현 + **v2 에서 v1 의 결함 3개를 고쳤다.**

| | 구성 |
|---|---|
| 포즈 | pose_v4 + spine(프로파일). A = 요추 신전 + 골반 전방경사 / B = 중립 |
| 팔 | **월드에서 고정** — 상완 수직(`arm_flex = root_pitch`) · 전완 수평(팔꿈치 ~87°) · 손 수평(손목 0) |
| 접지 | `balance.ProneGeometry` — 아래팔을 **원뿔 표면**(근위 52 · 원위 26 mm)으로, 발끝(ToeBase) 22 mm |
| 손 | `grip.ground_preset("floor_flat")` — 손바닥을 펴고 손가락을 모아(10/14/6° · 손가락별 배율) 매트에 |
| QC | `qc.prone_checks` (플랭크 4점 엎드림 전용, 21항목) — 솔버(모델)와 렌더 메시가 같은 항목으로 판정 |
| 리그 | shared/formcheck_rig.blend (v3 둔근) · 매트 그레이(BM.DEFAULT) · 스튜디오 조명 |

## v1 → v2 (고친 것)

| | v1 | **v2** |
|---|---|---|
| 아래팔 접지 기준 | 팔꿈치·손목 **중점 45 mm** | **원뿔 표면 최저점** = 0 |
| 팔꿈치 살(메시) | **−36.6 mm 파묻힘** | −0.9 ~ +2.1 mm (접지) |
| 몸 높이(어깨) | 293 mm | **327 mm** (몸이 34 mm 올라감) |
| 손(메시) | 바닥에서 **+43 mm**, 부챗살처럼 벌어진 손가락 | 손바닥 **−0.9 mm** · 손가락 +1.2 mm · 엄지 −2.0 mm |
| 손허리 기울기 | — | 8.4° (hand_roll 14° 보정) |
| QC | 자체 수치만(게이트 미적용) | `qc.prone_checks` 21항목 — **B 전 항목 PASS**, A 는 의도 2항목만 FAIL |

## 실측 (렌더 매니페스트 · specs_06.json)

| 항목 | A HIP SAG | B STRAIGHT |
|---|---|---|
| 몸통선(표준 환산) | **168.6°** | **181.1°** |
| 골반 오프셋(어깨-발끝 선) | **−72 mm** | −5 mm |
| 골반 높이(바닥) | 131 mm | 199 mm |
| 요추 신전 | +9.0° | 0.0° |
| 아래팔 표면 접지 L/R | +1.6 / −1.6 mm | +2.1 / −2.1 mm |
| 발끝 접지 L/R | +1.6 / −1.9 mm | +1.3 / −1.4 mm |
| 상완 수직 / 전완 수평 | 0.1° / −1.9° | 0.1° / −2.0° |
| 팔꿈치 굽힘 | 87.0° | 86.9° |
| 손바닥 / 손가락 / 엄지(메시) | −0.9 / +1.3 / −2.0 mm | −0.9 / +1.2 / −2.0 mm |
| CoM 지지면 여유 | 244 mm | 245 mm |
| QC | FAIL 2(몸통선·골반 오프셋) | **PASS 21/21** |

A/B 는 `hip`·`shin`(골반 정렬)과 척추 프로파일만 다르고, 팔이 매트에 놓인 자리(상완 수직·전완 수평·
손바닥 평평)·발·카메라가 같다. 몸통 기울기가 달라 어깨각(`arm_flex`)만 따라간다 — 화면에서 팔 위치는
두 변형 모두 같다.

## 파일

- `fc06/solve_06.py` → `specs_06.json` (스펙 + 측정 + QC)
- `fc06/render06.py` — side | three | front | hip | hand (CYCLES, 스튜디오, 매트). 렌더 뒤 손을 **메시로** 재 QC 재판정
- `fc06/compose06.py` → `downloads/formcheck_06_plank_v2.png` (4400×2300) · `_card.png` (1080×1920)
- 공용: `balance.ProneGeometry`(원뿔 표면) · `grip.ground_preset/ground_metrics` · `qc.prone_checks`
- 손가락 프리셋: `fc01/finger_rig5.py` — `floor_flat`(손바닥 접지), `floor_fist`(주먹)
- `pose_v4` 에 `hand_roll`(손바닥 정렬 뒤 추가 트위스트) 추가
- 테스트: `shared/tests/test_prone_plank.py` (11건)

## 재현

```sh
cd /workspace/work/avsb/fc06 && python3 solve_06.py
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
$BL -b --factory-startup -noaudio -P render06.py -- specs_06.json 06B side  shots/s06B_v2.png 24 06B
$BL -b --factory-startup -noaudio -P render06.py -- specs_06.json 06A side  shots/s06A_v2.png 24 06A
$BL -b --factory-startup -noaudio -P render06.py -- specs_06.json 06B three shots/t06B_v2.png 24 06B
$BL -b --factory-startup -noaudio -P render06.py -- specs_06.json 06B hand  shots/hand06B.png 24 06B
python3 compose06.py
```

## 2026-12-03 수정 — CORE 점등

- hl 이 `GLUTES·CORE·RECTUS_ABDOMINIS`(B) / `ERECTOR_SPINAE·RECTUS_ABDOMINIS`(A) 였다. `RECTUS_ABDOMINIS` 는
  char1 에 **없는 그룹**이라 점등이 조용히 무시됐다(복부가 안 빛나던 카드). `CORE` 하나로 고쳤다.
- `CORE` 마스크를 복직근 하부(아랫배, z 1.015~1.16)까지 **합집합**으로 넓혔다 — 예전에는 늑골·흉부에만 걸려
  플랭크에서 코어 발광이 가슴에 앉아 보였다. 합집합이라 fc05 의 '늑골 벌어짐' 점등은 그대로다.
- 매트 톤 rev.2 · 쇼츠 발광 rev.2 로 재렌더(2026-12-03 비교 시트 `downloads/formcheck_matte_gray_upgrade_sheet.png`).

## 남은 한계

- 이 리그의 손허리(너클 선)는 손바닥 법선에 대해 ~14° 기울어 있어 `hand_roll` 상수로 보정한다.
  리그를 다시 만들면 그 상수는 재측정 대상이다(값은 `grip.GROUND_MODES`).
- 아래팔은 원뿔 근사다(근위 52 · 원위 26 mm) — 굽힘근 덩어리의 요철은 재지 않는다.
- A 의 몸통선은 표준 밴드(175~185) 밖이라 게이트가 FAIL 로 잡는다(의도된 나쁜 자세).
