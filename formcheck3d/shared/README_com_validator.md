# com_validator — 공용 지지면(Support Polygon)·CoM 검증기 (rev.6)

`work/avsb/shared/com_validator.py` · Blender 없이 도는 순수 numpy 모듈.
01번 스쿼트 전용 계산이 아니라 **02~14번이 같은 코드로 판정**받기 위한 공용 장치다.

## 1. 무엇을 판정하나
전신 질량중심(CoM)의 **수직 투영이 발/손 지지면(볼록 껍질) 안에 있는가**를 mm 단위로 계산한다.
지지면 밖이면 그 자세는 실제 사람이 버틸 수 없다(넘어진다).

- 분절 질량(Winter 2009): 머리+목 8.1 · 흉곽 35.5 · 골반 14.2 · 상완 2.8×2 · 전완 1.6×2 · 손 0.6×2 · 대퇴 10.0×2 · 정강이 4.65×2 · 발 1.45×2 = 100.0%
- 외부 중량(바벨·덤벨·케틀벨): `load=[{"mass_kg": 60, "pos": [x, y, z]}]` 로 같은 식에 합산
- 지지면: 자세 후 지면(z≈0)에 닿은 메시 정점들을 볼록 껍질로 묶은 다각형. 접지가 좁아지면(뒤꿈치 들림) 지지면·여유가 자동으로 줄어든다.

## 2. 동작 유형 — `support_mode`
| mode | 쓰는 동작 | 접지 패치 | 기준점 | 추가 검사 |
|---|---|---|---|---|
| `dual_foot` | 스쿼트(정답) · 데드리프트 · 오버헤드프레스 · 로우 · 컬 · RDL | left_foot / right_foot | mid_foot(발 중앙) | 각 발 접지면 위에 CoM |
| `forefoot` | 뒤꿈치 들림 · 카프레이즈 | left_forefoot / right_forefoot | ball_center(발볼 중심) | 각 발 접지면 위 |
| `split_stance` | 런지·스텝 | front_foot / rear_foot | all(전체 지지면) | — |
| `four_point` | 푸시업 · 플랭크 | hands / feet | all | — |
| `single_foot` | 한 발 균형 | left_foot | mid_foot | 각 발 접지면 위 |
| `seat` | 벤치프레스 · 힙스러스트 | seat | all | — |
| `hang` | 풀업(봉) | hands(봉 접점) | all | — |

## 3. API
```python
import com_validator as CV

res = CV.evaluate(
    POS,                       # {본이름: (x,y,z) m} — Hips/neck/Head/…UpLeg/Leg/Foot/ToeBase/Arm/ForeArm/Hand
    {"left_foot": pts, "right_foot": pts},   # 접지 정점 Nx3 (자세 후, 지면 z≈0)
    mode="dual_foot",
    reference="mid_foot",      # "all" | "mid_foot" | "ball_center" | 패치 이름
    ap_tolerance_mm=30,        # 기준점 대비 허용 오프셋
    min_margin_mm=10,          # 지지면 경계까지 최소 여유
    load=None,                 # 외부 중량
    hands={...}, feet={...}, head_top=(x,y,z),   # 메시 실측점(정확도↑)
)
res["verdict"]        # "PASS" / "FAIL"
res["offset_mm"]      # 기준점 대비 CoM 오프셋(+ = 앞)
res["margin_mm"]      # 지지면 경계까지 여유(음수 = 지지면 밖)
res["support"]        # 껍질 좌표·면적·AP 구간·패치별 구간
res["checks"]         # 항목별 {name, value, limit, ok}
```
좌표계는 `pose_bl` 과 같다: +X 캐릭터 왼쪽, **+Y 뒤 / −Y 앞**, +Z 위, 단위 m. 보고는 `ap = −y`(클수록 앞), mm.

## 4. 자체 시험
```
python3 work/avsb/shared/com_validator.py
```
7종이 통과해야 한다: 서기·스쿼트B(평발)·스쿼트A(뒤꿈치) PASS / rev.5식 벽짚기 자세 FAIL /
푸시업(four_point)·런지(split_stance) PASS / 60kg 중량이 CoM을 앞으로 이동.

## 5. 새 동작에 쓸 때 (02~14)
1. `exercise_biomechanics_standard.json` 의 해당 항목 `support_mode` 를 확인한다.
2. 렌더 스크립트(`render6.py` 패턴)에서 자세 후 메시 정점 중 `z < 6mm` 를 모아 패치로 나눈다.
3. `CV.evaluate(...)` 결과를 매니페스트에 `com=` 으로 저장하고, 시트/카드에
   **CoM 수직투영 · 지지면 바 · 오프셋(mm) · PASS/FAIL** 을 작도한다(`compose6.py` 의 `annotate_side`).
4. 각도 기준(`standard.side`)과 CoM 규약(`com_rule`)을 둘 다 만족해야 정답(B)으로 인정한다.

## 6. 마네킹 보정(중요)
`formcheck_rig_v5.blend` 는 **오른 정강이가 왼쪽보다 12.6mm 짧고 오른 발바닥이 2°가량 기울어져** 있다.
같은 각도를 주면 오른 발만 5.6mm 뜨고 발끝이 들려 '양발 접지' 지지면이 성립하지 않는다.
공용 렌더러의 `level_feet()` 이 오른쪽 정강이(`shin_R`)·발목(`ankle_R`)만 1~3° 보정해 두 발바닥을 같은 평면에 올린다.
→ 02~14도 같은 함수를 그대로 쓰면 된다(각도 표기는 왼쪽 다리 기준).
