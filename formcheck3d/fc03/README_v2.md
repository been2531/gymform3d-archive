# formcheck.ink 03 deadlift_setup — rev.2 (몸 위 척추선 제거 + 매트 그레이 마네킹)

rev.1 반려 2건을 **공용 모듈**로 고친 판이다. 특정 편·좌표를 예외 처리하는 땜질은 없다.

## 산출물

| 경로 | 내용 |
|---|---|
| `downloads/formcheck_03_deadlift_setup_v2.png` | 4400×2600 검수 시트 (좌: 카드 미리보기 / 우: A·B 각 ①측면 ②요추 확대 ③정면 ④척추·자세·기구 실측 ⑤그립 ⑥솔버·QC ⑦CoM 분절 / 우측 상단: 그립·기구 1:1) |
| `downloads/formcheck_03_deadlift_setup_v2_card.png` | 1080×1920 완성 카드 |
| `work/avsb/fc03/shots_v2/` | rev.2 렌더 8장 (l3·s2·f2 ×A/B, h4, barB) |
| `work/avsb/fc03/_overlay_v2.json` | 이번 합성에서 켠/끈 주석 레이어 기록 |
| v1 (`..._v1.png`, `..._v1_card.png`) | **덮어쓰지 않음** — 비교용 보존 |

## 1. 몸 위 척추선 제거 — `work/avsb/shared/overlay_policy.py` (신규)

rev.1 은 몸통 위에 척추 관절선(실선)·관절 노드·중립 기준 점선(현)을 겹쳐 그렸다.
3D 메쉬의 요추·둔근 발광과 척추 실루엣만으로 A/B 가 구분되는데 선이 실루엣을 끊고 지저분했다.

- `BODY_LAYERS`(`spine_curve`·`spine_nodes`·`spine_chord`·`spine_label`)는 **발표 산출물에서 금지**.
- 프로파일: `card`(주석 0) · `sheet`(바닥·지지면·합성 CoM 수직선·바 기준선만) · `render`(굽지 않음) · `diagnostic`(내부 원인 분석용, 납품 금지).
- `OV.check(cfg, drawn=…)` 가 금지 레이어를 그렸으면 **예외**를 던진다. compose9 이 합성 끝에 호출하고, 실제로 그린 레이어(`DRAWN`)를 `_overlay_v2.json` 에 남긴다.
- 몸 위에 있던 수치 칩은 **패널 모서리 칩**(`corner_notes`)으로 이동 — ①·② 패널 좌상단 "요추 굴곡 19.0° · 궁 23.3 mm".

`compose9.py` 는 `spine_overlay()`/`side_overlay()` 가 **cfg 가 켠 레이어만** 그리도록 바뀌었고,
기본값이 `FC_VERSION=v2` 라 v1 산출물을 덮지 않는다. `render03.py` 는 원래 선을 굽지 않았음을 확인했고(오버레이는 합성 단계 전용),
매니페스트 레코드에 `body_tone`·`overlay` 정책을 남긴다.

## 2. 매트 그레이 바디 톤 — `work/avsb/shared/body_material.py` (신규)

rev.1 은 base 0.60 선형(≈ sRGB 0.8) · roughness 0.44 · spec 0.35 → 키 라이트 560 W 에 물려 **석고 흰색**.

| | base (선형) | roughness | specular | 라이트 배율 | 몸통 중앙값 sRGB |
|---|---|---|---|---|---|
| `clay_white` (rev.1) | 0.600 | 0.44 | 0.35 | ×1.00 | **0.83** |
| **`matte_gray` (rev.2 기본)** | **0.200** | **0.64** | **0.22** | **×0.85** | **0.61** |
| `matte_graphite` (대안) | 0.150 | 0.66 | 0.20 | ×0.70 | ~0.55 |

- 알베도만 낮추면 AgX 뷰트랜스폼 롤오프에 눌려 "회색 칠한 흰 마네킹"이 된다 → 라이트도 함께 낮춘다.
- **hl 발광 경로(HL_TINT_EMIT / HL_EMIT / Emission)는 건드리지 않는다.** 몸이 차분해질수록 빨강/초록 대비가 올라간다.
- 적용 지점: `render03.py` 가 `bpy.ops.wm.open_mainfile` 직후 `BM.apply(preset=os.environ.get("BODY_TONE", "matte_gray"))`.
  `formcheck_rig.blend` 파일은 **수정하지 않았다**(공용 규칙은 모듈에 있고, 01·02 기존 산출물은 그대로).
- 측정: 몸통(alpha>200, 채도<0.12) 분포 — rev.1 0.83 / 0.88 / 0.31 → rev.2 0.61 / 0.71 / 0.07 (중앙값 / p90 / p10).

## 3. 렌더 파라미터 — 승인된 프레이밍을 기본값으로 고정

rev.1 샷은 `SIDE_YAW=25`, `BAR_YAW=20` 으로 찍혀 있었다(환경변수). 이번에 env 없이 재렌더했더니
기본값 8° 로 찍혀 프레이밍이 달라졌고(카메라 yaw 25→8), **되돌려 다시 렌더**했다.
같은 실수가 04~14번에서 반복되지 않도록 기본값을 승인 프레임으로 바꿨다:

- `SIDE_YAW` 기본 **25.0** (side·lumbar 공통), `BAR_YAW` 기본 **20.0** (bar) — 이전 8.0
- `LUMBAR_ORTHO` 1.22, samples 40, DENOISE 1, BOUNCES 4 (기존과 동일)

검증: `03A side` 카메라 = ortho 1.2763 · target [0.0152, 0.0136, 0.5589] 로 v1 레코드와 **완전 일치**,
알파 bbox·무게중심도 v1 과 동일(439, 690) → 같은 프레임임을 수치로 확인.

## 재현

```sh
# 1) 렌더 (Blender 4.5.17) — 8장
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
cd /workspace/work/avsb/fc03
BODY_TONE=matte_gray /workspace/tools/blender-4.5.17-linux-x64/blender -b --factory-startup -noaudio \
  -P render03.py -- specs_03.json 03A lumbar shots_v2/l3_A.png 40     # …8장 반복

# 2) 합성 (v2 시트·카드)
python3 compose9.py                     # FC_VERSION=v2 기본, FC_SHOTS=shots_v2 기본

# 3) 대안 톤으로 보고 싶을 때
BODY_TONE=matte_graphite … (8장) → FC_SHOTS=shots_graphite python3 compose9.py
```

> 이 러닝 환경의 Blender 는 libXrender·libXfixes·libXi·libxkbcommon 이 없어 실행되지 않는다.
> Debian .deb 를 `work/avsb/tools/xlibs/` 에 풀어 `LD_LIBRARY_PATH` 로 붙여 쓴다(시스템 변경 없음).

## 테스트

`python3 -m pytest work/avsb/shared/tests -q` → **67 passed** (기존 52 + 신규 15)
신규: `tests/test_overlay_and_tone.py` — ① 카드·시트·렌더 프로파일에 몸 위 레이어 0 ② 금지 레이어를 그리면 예외
③ 매트 프리셋 규칙(base ≤0.5 · rough ≥0.55 · spec ≤0.30 · 라이트 ≤1.0) ④ 발광 경로 불변(glow×1.0).

## 남은 한계 / 확인할 것

1. **01·02번은 rev.1 흰색 그대로다.** 이번 톤은 `render03.py` 에만 연결했다. 같은 그레이로 통일하려면 01·02 렌더 스크립트에
   `BM.apply()` 를 붙여 재렌더해야 한다(사용자 판단 필요).
2. `gymform3d-archive/avsb` 는 구조가 달라(`shared/`·`fc03/` 없음) 이번 변경을 미러링하지 않았다. GitHub 반영 경로는 사용자 결정.
3. 톤은 `matte_gray` 로 확정했지만, 더 어두운 `matte_graphite` 대안 카드도 만들어 두었다(`_tone/card_tone_options.png`).
4. 바닥·지지면·CoM 수직선·바 기준선은 시트에 유지했다(브리프 허용 범위 — "바닥 기준선만 유지/최소화").
   카드에는 주석이 하나도 없다.
