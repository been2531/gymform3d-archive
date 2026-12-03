# formcheck 09 RDL — 루마니안 데드리프트 (A 무릎 굽힘/스쿼트 · B 힙 힌지, 2026-12-02)

`shared/exercise_catalog_db.json` **09 rdl_hinge** 스펙 구현. 시리즈 9번째 카드.

| | 구성 |
|---|---|
| 변수 | 무릎 굴곡 + 골반 후방 이동 — A 45.2° / +52 mm · B 19.4° / +179 mm (카탈로그 40~50·40~70 / 15~22·150~210) |
| 고정 | **바 높이 700 mm** · **바-넙다리 거리 78 mm** · 발(엉덩이너비) · 척추 중립 · 카메라 |
| 바 | 올림픽 바 20 kg + 10 kg×2장×2 = **60 kg** (325 mm 판 — 450 mm 판은 무릎을 가린다) |
| 그립 | 오버핸드, 어깨너비 · 너클 정렬 · 썸리스 금지 |
| QC | `qc.evaluate(task="hold")` + 바-넙다리 거리·골반-무릎 높이 |
| 리그 | shared/formcheck_rig.blend · 공용 복장(`mannequin_gear`) · 스튜디오 조명 |

## A/B 실측

| | A KNEE BEND / SQUAT | B HIP HINGE |
|---|---|---|
| 무릎 굴곡 | **45.2°** | 19.4° |
| 골반 후방 이동 | +52 mm | **+179 mm** |
| 정강이 기울기 | **+17.8°** (앞으로) | −4.4° (수직) |
| 몸통 기울기(측정) | 21.9° | 29.3° |
| 바 축 높이 | 700 mm | 700 mm |
| 바-넙다리 거리 | 78 mm | 78 mm |
| CoM 여유 | +33 mm | +108 mm |
| QC | PASS | PASS |

두 자세 모두 '인간이 할 수 있는' 자세이고, A 가 틀린 이유는 각도가 아니라 **일하는 근육**이다 —
무릎이 굽으면 정강이가 앞으로 기울고(17.8°) 대퇴사두가 하중을 받으며, 햄스트링은 늘어나지 않는다.
B 는 같은 바 높이를 무릎이 아니라 고관절로 만든다(골반 +179 mm, 정강이 수직).

## 왜 공통 깊이가 700 mm 인가 (이 리그의 한계, 실측 근거)

이 마네킹은 **다리 도달(폐쇄식 시상면) 780 mm · 손목까지 팔 476 mm** 로 실제 1.72 m 인체보다
다리가 짧고 몸통이 길다. 카탈로그의 `torso_incline 70~85°`(등이 거의 수평)를 그대로 쓰려면
어깨가 발 앞으로 30 cm 이상 나가야 하고, 그 자리에서 바를 들면 합성 CoM 이 발끝을 벗어난다(실측:
몸통 60°·골반 뒤 180 mm 에서 여유 −81 mm). 그래서 **양 변형이 균형을 지키는 가장 낮은 바 높이
700 mm** 를 공통 깊이로 잡았다. 이 값에서 몸통은 22~29° 로, 실제 RDL 사진보다 얕은 힌지다.
깊이를 더 내리려면 리그 자체(다리 길이)를 바꿔야 한다 — 종목별 스펙으로는 풀 수 없다.

## 파일

- `fc09/solve_09.py` → `specs_09.json` · `_qc09.json`
  - `leg_from()`: (무릎 굴곡, 골반 뒤) → hip·shin·골반 높이 닫힌 식. `closure.solve_leg` 는 acos 양의
    가지만 써서 **힙 힌지(정강이가 뒤로 기움)를 표현하지 못한다**(스쿼트 전용) — 여기서 직접 푼다.
    pose_v4 실측 규약: 무릎 굴곡 = hip + shin, 골반 뒤 = L1·sin(hip) − L2·sin(shin).
  - `solve_pose()`: 몸통 각은 바 높이, 어깨 굴곡은 바-넙다리 거리 목표로 4회 교대 이분 탐색.
- `fc09/render09.py` — 공용 `shared/render_hold.py` 래퍼(side | three | front | hand | leg)
- `fc09/compose09.py` → `downloads/formcheck_09_rdl.png` (4400×2560) · `_card.png` (1080×1920)
- 테스트: `shared/tests/test_curl_rdl.py`

## 재현

```sh
cd /workspace/work/avsb/fc09 && python3 solve_09.py
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export DENOISE=0 SIDE_YAW=30   # OIDN 은 동시 렌더에서 메모리 초과가 난다(샘플 40~48로 대체)
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
for v in 09A_bottom 09B_bottom; do
  $BL -b --factory-startup -noaudio -P ../shared/render_hold.py -- specs_09.json $v side  shots/s$v.png 40 $v lower
  $BL -b --factory-startup -noaudio -P ../shared/render_hold.py -- specs_09.json $v three shots/t$v.png 40 $v lower
  $BL -b --factory-startup -noaudio -P ../shared/render_hold.py -- specs_09.json $v leg   shots/leg$v.png 40 $v lower
done
python3 compose09.py
```

## 복장·카메라 규약

- 복장은 공용 `mannequin_gear.ensure_gear(mesh, arm)` / `sync_gear_hl(mesh)` 두 줄로만 붙는다(종목별 복장 코드 없음).
  2026-12-02 확정 복장(민무늬 두부 · 차콜 숏 비니 · 심리스 쿼드 쇼츠)이 공용 블렌드에 구워져 있다.
- 측면 컷은 `SIDE_YAW=30` — 0~16° 에서는 바의 판(플레이트)이 몸통·무릎 앞을 지나 자세를 가린다.
  30° 에서 판이 몸에서 벗어나 상완·무릎이 보인다. 시트의 각도 수치는 **모델 실측값**이지 화면 투영값이 아니다.
- `DENOISE=0` + 24~48 샘플 — OIDN 은 동시 렌더에서 메모리 초과가 난다.

## 남은 한계

- 몸통 기울기가 A 21.9° / B 29.3° 로 실제 RDL(45~70°)보다 얕다 — 위 '공통 깊이' 항목 참조.
- char1 에 햄스트링·둔근 패치(`Left_HAMSTRINGS`·`GLUTES`)는 있지만 쇼츠가 덮는 부위라 측면에서
  초록 발광이 작게 보인다. A 의 빨강(`Left_QUADS`)은 무릎 위 앞쪽으로 분명히 보인다.
- 바-넙다리 거리는 **뼈선(고관절-무릎)에서 잰 값**이다. 손이 넙다리 바깥(x≈±0.26 m)에 있어 3D
  충돌은 없지만, 시상면 투영에서는 바가 넙다리 앞 78 mm 에 겹쳐 보인다 — 표면 여유는 약 10 mm.
