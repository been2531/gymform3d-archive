# formcheck 07 bent_over_row — 벤트오버 로우 (A 몸통 반동 / B 고정 힌지, 2026-12-02)

`shared/exercise_biomechanics_standard.json` 의 07(벤트오버 로우) 스펙 구현.

| | 구성 |
|---|---|
| 자세 | 힙 힌지 — 골반 높이 0.73 m · 뒤 0.23 m (`closure.solve_leg` → hip 23° · shin 4°) · 몸통 44° 위 |
| 무릎 | 35.6° 굽힘 (스펙 15~30 — 이 리그 다리 길이에서 균형점이 35) |
| 바 | 올림픽 바 40 kg (10 kg×2) — **손에 들려** 있다 (`Barbell.hold`, 손 앵커 중점) |
| 그립 | `grip.mode_preset("pull")` · `bar_grip` · 너클 정렬(`prop_ik.twist_hand`) |
| QC | `qc.evaluate(task="hold")` — 바 축 수평·플레이트 바닥 여유·바-정강이·바-몸통·바가 어깨 아래 + 그립·척추·CoM·ROM |
| 리그 | shared/formcheck_rig.blend · 매트 그레이 · 스튜디오 조명 |

## A/B — 하단은 같고 상단만 다르다

| | A TORSO SWING | B LOCKED HINGE |
|---|---|---|
| 하단 몸통 각 | 46.0° | 46.0° |
| 상단 몸통 각 | **31.3°** (힙 신전 −14.7°) | **46.0°** (고정) |
| 바 높이 변화 | +82 mm | **+303 mm** |
| 바-어깨 거리 변화 | **0 mm** (팔이 그대로) | **−297 mm** (팔이 당긴다) |
| 팔꿈치 굽힘(상단) | 4° | **120°** |
| QC | 하단 PASS · 상단 **FAIL**(몸통 각 — 의도) | 하단·상단 **PASS** |

A 는 힙이 일어난 만큼만 바가 올라가고(광배 이완, 요추 신전근·둔근이 하중), B 는 몸통을 잠근 채
팔이 바를 30 cm 당긴다. 실측 증거는 스펙의 `measured_proof`(몸통 기울기 변화° · 바 높이 변화 mm)에
**바-어깨 거리 변화**를 더한 것이다.

## 파일

- `fc07/eval07.py` — 포즈 평가기(다리·척추·손 앵커·바 hold·CoM·그립). 렌더도 같은 함수를 쓴다
- `fc07/solve_07.py` → `specs_07.json` · `_qc07.json` (QC 4변형 + phases 요약)
- `fc07/render07.py` — side | three | front | hand | bar | spine (그립 캘리브레이션 = 손 메시 최소 반경 → 샤프트)
- `fc07/compose07.py` → `downloads/formcheck_07_bent_row.png` (4400×2560) · `_card.png` (1080×1920)
- 테스트: `shared/tests/test_bent_row.py`

## 재현

```sh
cd /workspace/work/avsb/fc07 && python3 solve_07.py
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
for v in 07A_bottom 07A_top 07B_bottom 07B_top; do
  $BL -b --factory-startup -noaudio -P render07.py -- specs_07.json $v side shots/s$v.png 20 $v
done
$BL -b --factory-startup -noaudio -P render07.py -- specs_07.json 07B_top three shots/t07B_top.png 20 07B_top
$BL -b --factory-startup -noaudio -P render07.py -- specs_07.json 07B_top hand  shots/hand07B_top.png 20 07B_top
python3 compose07.py
```

## 남은 한계

- 이 리그의 버텍스 그룹에는 광배·능형근·이두가 없다(코어·척추신전근·둔근·사지). 그래서 B 의 초록
  하이라이트는 **당기는 팔**(위팔·아래팔)로 표시했다 — 그림의 뜻("팔이 당긴다")은 같다.
- 무릎 굽힘 35.6° 는 스펙(15~30)보다 조금 깊다. 골반을 23 cm 뒤로 보내 균형(CoM 여유 +29 mm)을
  잡은 이 리그의 다리 길이에서 나오는 값이다 — 스펙 상한 +6°.
- 바는 손 앵커 중점에 놓이므로 좌·우 손의 잔차가 ±4 mm (손 프레임이 정확한 거울이 아니다).
  렌더에서 그립 캘리브레이션으로 손 메시 최소 반경 = 샤프트 반지름에 맞춘다.
