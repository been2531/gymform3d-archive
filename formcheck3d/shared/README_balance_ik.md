# 공용 밸런스 IK 모듈 (work/avsb/shared/)

01~14번 전 동작이 **같은 몸·같은 자·같은 게이트**를 쓰도록 만든 모듈 묶음.
Blender 없이 도는 부분(skeleton·closure·env_model·balance·qc)과 리그 1회 실측(extract_skeleton)으로 나뉜다.

```
extract_skeleton.py ──► skeleton.json ──► skeleton.py ──┐
natural_pose_priors.json ──► env_model.py ─────────────┼─► balance.py ──► qc.py ──► (렌더)
env_biomechanics_matrix.json ──► closure.py ───────────┘
                                    com_validator.py ──► qc.py 가 확장
```

| 파일 | 입력 | 출력 | 비고 |
|---|---|---|---|
| `extract_skeleton.py` | `formcheck_rig_v5.blend` | `skeleton.json` | Blender 안에서만. 1회 실행 |
| `skeleton.json` | — | 관절 머리·분절 길이·발 접지 기하 | `segments_rep`, `feet`, `asym_mm` |
| `skeleton.py` | 스펙 | 관절 좌표·CoM·지지면·감도 | `pose_v4.solve()` 의 D 를 그대로 적용 |
| `closure.py` | 깊이(h)·골반 위치(d) | hip/shin 각·배굴곡 요구·수리안 | 닫힌 식(코사인 법칙) |
| `env_model.py` | `pose_spec/v2` | `PoseProblem` | 의도·환경·ROM → 물리량 |
| `balance.py` | `PoseProblem` | q*·진단·스펙 | 4 시작점 결정적 패턴서치 |
| `natural_pose_priors.json` | — | 밴드·임계·가드 | 솔버와 QC 가 공유하는 유일한 수치원 |
| `qc.py` | `PoseProblem`+`evaluate` | PASS/WARN/FAIL·25항목 | 렌더 전 100%컷 게이트 |
| `com_validator.py` | 관절좌표+접지점 | 지지면·CoM 판정 | rev.6 공용 검증기(대체하지 않고 확장) |
| `foot_level.py` | measure 콜백 | ankle_R/shin_R | 좌우 발 평탄화(2변수 뉴턴). 현재 파이프라인은 캡 상수+TILT_R_DEG 를 쓴다(아래 한계 참조) |

## 계약
- **각도를 저작하지 않는다.** 스펙은 의도(깊이)·환경(신발·스탠스)·제약(ROM·지지모드)만 담는다.
- **솔버의 몸 = 렌더의 몸.** `skeleton.py` 는 `pose_v4` 의 회전을 그대로 적용한다. 차이는 손가락(질량 0.6%)뿐이며,
  `tests/test_balance_ik.py::test_skeleton_matches_rendered_mesh` 가 렌더 매니페스트와 12 mm 이내로 대조한다.
- **임계는 파일에만.** 밴드/실패 임계를 바꾸려면 `natural_pose_priors.json`(또는 matrix) version 을 올린다.
- **결정적.** 시드 없음, 좌표 순서 고정. 같은 스펙이면 같은 해.

## QC 게이트 4범주 (25항목)
1. 물리 — CoM 지지면 내부, 경계 여유, 기준점 오프셋, 양발 접지 높이차, **무팔 CoM**
2. 해부 — 무릎/고관절/몸통/발목 캘리브레이션, ROM hard limit
3. 측정 — 카메라 yaw, 오쏘 투영 오차, 해석모델 vs 메시 CoM
4. 자연자세 — 골반-무릎 높이, hip_back, 정강이-몸통 평행성, 몸통, 무릎, 고관절, 어깨굴곡, 팔꿈치,
   **의자 앉기 복합 가드**

## 테스트
```sh
python3 -m pytest work/avsb/shared/tests -q     # 26 passed
```
렌더 매니페스트(`fc01/_manifest7.jsonl`)나 `_qc7.jsonl` 이 없으면 그 두 테스트는 skip 된다.

## 알려진 한계
- **좌우 발 레벨링**: 오른발 rest 기울기는 상수 `balance.TILT_R_DEG = -2.0` 으로 고정하고, 높이는
  `balance.level_feet`(해석) + `probe_pose.level_feet`(메시 1D 보정)이 맞춘다. 메시에서 기울기까지 반복
  보정하면 '접지 정점 선택' 불연속 때문에 진동한다(실측: 오른 발목 47.9° → 한쪽 뒤꿈치만 9 mm).
  `foot_level.py` 는 그 시도(2변수 뉴턴)의 기록이며 현재 호출되지 않는다.
- 모델의 forefoot 접지는 메시보다 조금 넓거나 좁다(발바닥 단면 모델). A 변형의 여유가 모델에서 10~30 mm
  다르게 나온다 → 최종 판정은 메시(_qc7.jsonl) 값이 기준.
- 렌더 좌표계와 모델 좌표계의 절대 z 는 6 mm 상수 오프셋이 있다(접지 임계 z<6 mm 규칙 차이).
- 무릎-골반 배분은 아직 prior 밴드로만 다룬다(관절 모멘트 최소화는 범위 밖).
