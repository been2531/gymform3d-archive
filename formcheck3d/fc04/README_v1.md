# formcheck.ink 04 bench_press — v1 (공용 벤치 · 누운 5점 접지)

04번 **벤치프레스(엉덩이 뜸)** 를 **공용 모듈 확장**으로 제작·검수한 판이다.
특정 편·좌표를 예외 처리하는 땜질은 없다. 05~14번이 같은 모듈로 이어진다.

## 산출물

| 경로 | 내용 |
|---|---|
| `downloads/formcheck_04_bench_press_v1.png` | 4400×2600 검수 시트 (좌: 카드 미리보기 / 우: A·B 각 ①전신 ②둔근-패드 1:1 ③¾ / ④5점 접지 실측 ⑤자세·척추 ⑥바·그립 ⑦솔버 ⑧QC 게이트 / 우측 상단: 그립·발 1:1) |
| `downloads/formcheck_04_bench_press_v1_card.png` | 1080×1920 완성 카드 |
| `work/avsb/fc04/shots/` | 렌더 8장 (`s2_{A,B}` 전신 · `t2_{A,B}` ¾ · `g2_{A,B}` 둔근 1:1 · `ft_B` 발 1:1 · `h4_B` 그립 1:1) |
| `work/avsb/fc04/specs_04.json` · `_qc04.jsonl` | 렌더 입력 스펙 · QC 기록 |
| `work/avsb/fc04/_manifest_04{A,B}.jsonl` | 렌더별 메시 실측 매니페스트 |
| `work/avsb/fc04/_overlay_v1.json` | 이번 합성에서 켠/끈 주석 레이어 기록 |

## A / B 정의 (단일변수)

| | A — 엉덩이 뜸 | B — 5점 접지 |
|---|---|---|
| 몸통 아치 | `torso −4.2°`, spine `bench_arched` (골반 −6.5 · 요추 +3.25×2) | `torso −1.1°`, spine `neutral` |
| 둔근-패드 (메시) | **+59.4 mm (뜸)** | **+0.4 mm (접지)** |
| 상배부-패드 / 머리-패드 | −1.4 / −0.3 mm | +0.1 / −0.3 mm |
| 좌발 / 우발-바닥 | +0.2 / +0.1 mm | +0.3 / +0.2 mm |
| 요추 아치(궁 높이) | 8.7 mm | 0.1 mm |
| 고관절 높이(패드 위) | 202 mm | 142 mm |
| 바 축 · 그립 폭 · 손목 트위스트 | **A = B (완전 동일)** | 282 mm(패드 위) · 480 mm |

`A/B 통제` 게이트(solve_04)가 바 위치·높이·그립 폭·좌우발·머리·상배부·그립 접촉·손목
트위스트를 **전부 ±0.5 mm(각 ±0.5°) 이내**로 확인한다. 달라지는 것은 둔근 접지(+60.6 mm)와
요추 아치(+8.6 mm)뿐이고, 고관절 높이(+60.2 mm)·무릎 굴곡(−11.4°)은 그 **물리적 결과**다
(발을 같은 자리에 두고 골반만 들면 다리 각이 따라온다 → INFO 로 남긴다).

## 1. 기구 — `shared/equipment.py` 확장

- `BENCH_SPECS`: 높이 **450 mm**(430→450, 5점 접지와 발바닥 접지가 동시에 성립하는 높이) ·
  패드 300×1200×70 mm · 프레임/다리/받침 치수.
- `Rack` (신규): 업라이트 내경 1100 mm · 높이 1150 mm · **J-hook 900 mm** · 바닥 받침 1300 mm.
  `hooks()` · `bar_rest()` · `mesh_primitives()`.
- `BenchPressStation` (신규): 벤치 + 랙 + 바를 **한 배치로** 묶는다(04·12 공용).
  패드 헤드 쪽 끝 +0.10 m 에 랙을 세우고, `bar_over_chest(y, z)` 로 '든 바'의 축을 지정한다.
- `Barbell.hold(axis_z_m)`: 바를 **공중에 든** 자세는 '플레이트가 바닥에 닿은' 규약이 아니다 →
  축 높이를 직접 받는다(03번 `place()` 는 그대로).

## 2. 누운 자세 FK — `fc01/pose_v4.py`(공용) 확장

- `root_rot(pitch)` · `apply_root(D, pitch, toe_follow=True)`: 몸 전체 강체 회전을 D 에
  **마지막에** 얹는다(`spine.apply`·`twist_hand` 뒤). `toe_follow` 는 발가락 본을 발과 같은
  방향으로 고정 — 서 있는 자세의 `toe=0`(지면 평평)이 누운 자세에서 **바닥에 평평한 발**이 된다.
- `hip_L` / `hip_R`: 좌·우 다리 길이가 달라(오른 정강이 −12.6 mm) 한 값으로는 두 발목을 동시에
  맞출 수 없다 → `shin_L/shin_R` 과 같은 방식으로 변마다 둔다.
- `measure()`: `root_pitch` 가 있으면 좌표를 **몸통 좌표로 되돌린 뒤** 잰다(각도는 몸에 대한 값).

## 3. 다리 폐쇄식 + 5점 접지 — `shared/balance.SupineGeometry` (신규)

- `fk_supine(sk, spec)` = pose_v4 → spine → root 회전.
- `legs_from_ankle(hip, ankle)`: 발목 목표 → (hip, shin) **시상면 2-link 폐쇄식**(반복 없음).
  pose_v4 `knee` 는 굴곡이 아니라 **포함각**(180−굴곡)이라는 점을 회귀 검산으로 고정했다.
- `place(spec, ankles)`: ① 패드에 앉히고(둔근·상배부 중 낮은 쪽 = 450) ② 머리 각을 풀어
  뒤통수를 패드에 닿게(1°≈2.6 mm) ③ 발목 목표로 다리를 닫는다.
- `ankle_targets(y, x)`: 두 발바닥(메시)이 z=0 에 닿는 **변마다 다른** 발목 높이
  (리그의 좌·우 발목 높이 차 4 mm + 메시 솔 오프셋 −3.8 mm 보정).

## 4. 5점 접지 판정 — `shared/com_validator.py` 확장

```python
c = CV.bench_contact_points(pos, D, pad_z=0.45, soles={...})
c["gaps_mm"]        # {"head": 0.1, "upper_back": 0.0, "glute": 59.4, "left_foot": 0.2, ...}  (+ = 뜸)
c["bench_contact_mm"]# 몸통 세 점 중 가장 뜬 거리 — 5점 접지의 결함 크기
CV.bench_checks(c)   # → QC 항목 (벤치 접촉 5점·점별 접지·5점 접지 수)
```

접점 오프셋은 **메시 실측값**이다(`formcheck_rig_v5`, 앙와위): 머리 `Head + (0, 0.1019, 0.090)`,
상배부 `0.35·Spine01 + 0.65·Spine + (0, 0.1247, −0.032)`, 둔근 `고관절 중점 + (0, 0.1412, 0.014)`.
상배부를 `Spine01`(흉추 하단)에만 두면 아치가 접점 높이에 반영되지 않아 **어깨뼈 높이(Spine 쪽)로
0.65 섞었다** — 이 한 줄이 A/B 둔근 들림 60 mm 를 만든다. `SUPPORT_MODES["bench_5pt"]` 도 추가.

## 5. 손 — `shared/prop_ik.arm_solve_world` · `grip.metrics(palm_normal=)`

- 팔 각도는 몸에 대한 값이므로 **월드 목표(바 그립점)를 몸통 좌표로 되돌려** 2-link IK.
- `grip.metrics` 에 `palm_normal` 인자를 추가: 손이 크게 돌아간 자세에서 rest 법선을 쓰면
  감싼 각·손바닥 여유가 틀린다(04 실측 wrap 10.9° → 101.7°, contact −1.7 → +0.3 mm).
- 그립 방향(몸통 좌표 `palm = (0, −0.4, 0.9)`)은 **메시 실측으로 골랐다**:
  양손 손-바 최소 반경 **13.99 / 13.99 mm**(바 반지름 14.0) → **관통 0.00 mm**, 좌우 대칭.
- 렌더 매니페스트가 프레임마다 손 메시 정점과 바 축의 반경거리를 다시 잰다(`mesh.grip_mesh`).

## 6. QC — 26항목 (B: 실패 0 · 경고 1)

- 기존 물리·해부·ROM·캘리브레이션 항목은 `BENCH_BANDS`(자세별 밴드)로 그대로 쓴다.
- `qc.evaluate(..., task="bench")`: 바닥 접지·정강이 거리·중족부·어깨-바 대신 **바-몸통 여유**·
  **패드 위 바 높이**로 판정한다(벤치에서는 앞의 넷이 의미가 없다).
- `qc.evaluate(..., proj=False)`: 누운 자세는 시상면이 화면 좌표계와 달라 투영 오차 검사를 끈다.
- B 의 유일한 경고는 **그립 감싼 각도(최소 지) 69.5° < 75°** — 4지 평균은 101.7°인데 한 손가락이
  덜 감긴다(리그 손가락 프리셋의 성질). 메시로는 15개 정점이 바에 닿고 관통 0 이다.
- A 는 **둔근 접지 61.0 mm** 로 FAIL — 이것이 이 편의 결함 그 자체다(나머지 4점·자세·ROM 은 통과).

## 재현

```sh
# 0) 포즈·QC (Blender 없이)
cd /workspace/work/avsb/fc04 && python3 solve_04.py

# 1) 렌더 (Blender 4.5.17) — 8장
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
RACK=0 $BL -b --factory-startup -noaudio -P render04.py -- 04B side  shots/s2_B.png 20
RACK=0 FC_CAM_REUSE=1 $BL ... -- 04A side  shots/s2_A.png 20     # 같은 카메라(A/B 비교)
RACK=1 $BL ... -- 04B three shots/t2_B.png 16 ;  RACK=1 FC_CAM_REUSE=1 $BL ... -- 04A three … 
RACK=0 $BL ... -- 04B glute shots/g2_B.png 20 ;  RACK=0 FC_CAM_REUSE=1 $BL ... -- 04A glute …
RACK=0 $BL ... -- 04B feet  shots/ft_B.png 16 ;  RACK=0 $BL ... -- 04B hand  shots/h4_B.png 16

# 2) 합성 (시트·카드)
python3 compose04.py
```

- `FC_CAM_REUSE=1`: `_cams.json` 의 카메라를 그대로 쓴다 → A/B 가 **완전히 같은 화면**.
- `RACK=0/1`: 랙을 켜고 끈다(전신·접지 1:1 은 랙을 빼서 구도를 좁힌다, ¾ 만 랙 포함).
- `BODY_TONE`(기본 `matte_gray`), `FILL`/`FILL_W`(채움광, 기본 260 W @ (−2.4,−1.6,1.7)), `DENOISE`/`BOUNCES`.
- 이 러닝 환경의 Blender 는 libXrender·libXfixes·libXi·libxkbcommon 이 없어
  `work/avsb/tools/xlibs/` 를 `LD_LIBRARY_PATH` 로 붙여 쓴다(시스템 변경 없음).

## 테스트

```
python3 -m pytest work/avsb/shared/tests -q   →  86 passed  (기존 72 + 신규 14)
```

신규 `tests/test_bench_5pt.py` 14건: ① 벤치 450·300×1200·랙 J-hook·`hold()` 축 ② root 회전 강체성
(관절 거리 보존)·`measure` 몸통 좌표 ③ 다리 폐쇄식이 알려진 포즈를 되먹인다 ④ place() 후 5점이
패드·바닥에 ⑤ 아치는 둔근만 띄운다(나머지 4점 접지) ⑥ gap 부호·bench_checks 레벨 ⑦ 04 A/B 단일변수
⑧ 결정성. `test_equipment_grip_spine.py` 의 벤치 높이 기대값은 430→450 으로 갱신(이유 주석).

## 남은 한계 / 확인할 것

1. **해석 모델 vs 메시**: 5점 접지에서 모델과 메시가 최대 1.6 mm 차이(A 상배부 −0.0 vs −1.4 mm)다.
   시트의 수치는 **메시 실측**을 쓰고, 모델은 포즈를 푸는 데만 쓴다(오프셋은 메시로 캘리브레이션).
2. **바와 가슴**: 바 축 z=732 mm 는 B 의 가슴 표면(712 mm)+반지름(14)+6 mm 다. A 는 아치로
   가슴이 722 mm 로 올라와 바가 4 mm 파고든다 — 바 위치를 A/B 동일하게 고정한 결과다(컨트롤 우선).
3. **그립 감싼 각도(최소 지) 69.5°** 경고 — 손가락 프리셋 성질. 특정 편 예외를 두지 않았다.
4. **랙**은 전신·접지 1:1 샷에서 뺐다(구도). 장비 규격은 `equipment.Rack` 에 있고 ¾ 샷에 나온다.
5. **멀리 있는 플레이트의 안쪽 면이 순검정**으로 나온다 — 키 라이트가 몸과 가까운 쪽 플레이트에
   가려서다. 채움광(`FILL_W`)을 두 방향으로 바꿔 봤지만 그 면은 살아나지 않았다. 시트·카드에서는
   어두운 배경과 붙어 '어두운 범퍼 플레이트'로 읽히지만, 다음 판에서는 ① 월드 앰비언트를 0.02~0.04
   올리거나 ② 플레이트를 10 kg(325 mm)로 줄이거나 ③ 멀리 있는 플레이트를 렌더에서 끄는 방법이 있다.
6. 01~03번은 이번 변경(벤치 450·`bench_arched`·per-side hip·`grip.metrics` 인자)의 영향을 받지 않는다
   — 전부 기본값이 기존 동작과 같다(테스트 86건이 회귀를 막는다). GitHub 푸시는 보류(브리프).
