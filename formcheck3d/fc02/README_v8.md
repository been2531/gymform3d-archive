# formcheck.ink 02 squat_knees — rev.8 (공용 밸런스 IK + 전두면 무릎 내밈)

## 산출물
- `downloads/formcheck_02_squat_knees_v2.png` — 4400×2600 검수 시트
  (좌: 카드 미리보기 / 우: A·B 각 ① 정면 ② 무릎 확대 ③ 발 접지 ④ 측면+CoM 작도
  ⑤ 손·팔 ⑥ 전두면·시상면 실측 ⑦ CoM 분절 기여 ⑧ 솔버 각도 ⑨ QC 게이트 25항목)
- `downloads/formcheck_02_squat_knees_v2_card.png` — 1080×1920 카드
- `work/avsb/fc02/` — `solve_02.py` · `frontal_pose.py` · `fk_eval.py` · `probe_pose2.py` ·
  `render8.py` · `compose8.py` · `specs_02.json` · `_qc02.jsonl` · `shots/`

## 공용 모듈은 그대로 쓴다
`work/avsb/shared/` 9종(extract_skeleton · skeleton · closure · env_model · balance ·
natural_pose_priors · qc · foot_level · com_validator)과 리그 `formcheck_rig.blend` rev.5
(`relaxed_open`)를 **수정 없이** 사용했다. 공용 테스트 26개도 그대로 통과한다
(`python3 -m pytest work/avsb/shared/tests -q` → 26 passed).
02번을 위해 로컬에 추가한 것은 4개뿐이다:

| 파일 | 역할 |
|---|---|
| `frontal_pose.py` | 전두면 자유도(valgus·femur_rot·foot_roll)를 **hip·ankle 고정**으로 푼다 |
| `fk_eval.py` | `balance.LegGeometry.evaluate` 의 전두면 확장 복제(qc 가 읽는 키 전부 동일) |
| `probe_pose2.py` | `probe_pose.py` + 전두면 solve(폐루프 메시 실측·좌우 발 평탄화) |
| `render8.py` | `render7.py` + `legs`(정면 다리 확대) 태그 + 전두면 실측 매니페스트(`kfrontal`) |

## rev.8 의 차이 — 변수가 시상면이 아니라 전두면이다
01번은 뒤꿈치 접지(시상면)가 변수였다. 02번의 변수는 **무릎 내밈(knee valgus)** 이므로

1. 시상면 자세(깊이 45 mm · 몸통 · 팔 · 스탠스)는 A/B **공통**으로 `env_model → balance` 가 한 번만 푼다
   (스펙의 `held_constant`). 두 변형의 솔버 각도가 같다: hip 97.3 · shin 34.25 · torso 31.0 · arm 49.1/15.1.
2. 전두면만 `frontal_pose.solve` 가 만든다 — **hip 과 ankle 을 고정한 채 무릎을 hip→ankle 축 둘레로 회전**.
   회전축 위의 두 점(hip·ankle)까지 거리는 회전이 보존하므로 |대퇴|·|정강이| 길이가 그대로이고 **발이 미끄러지지 않는다**
   (스펙의 '발목 x 위치 고정'). 대퇴 내회전은 새 넙다리 축 둘레 트위스트(무릎 위치 불변)로 준다.

### 왜 공용 `pose_v4.solve` 의 valgus 를 쓰지 않았나 (실측)
pose_v4 의 valgus 는 넙다리를 수평축으로 돌린 뒤 **정강이를 정강이 축 둘레로** 되돌려 발목의 '안쪽 좌표'만 맞춘다.
전두면 각이 커지면(02 A = 8~12°) 발목이 앞뒤·위아래로 함께 밀려 시상면 자세가 흐트러졌다 —
실측: **hip_back 148 → 223 mm, 무릎 굴곡 131.5 → 120.4°, CoM 기준점 오프셋 −17 → −87 mm** (QC FAIL).
→ 같은 몸(pose_v4 의 회전 D)에 전두면 회전만 정확히 얹는 `frontal_pose` 로 대체했다.

### 스탠스 정강이 전두 −4° — 두 변형 공통
리그에서 무릎 x 는 `hip + L1·sin(leg_out)`, 발목 x 는 `무릎 + L2·sin(shin_out)` 로 정해진다.
발을 8° 바깥으로 돌리면 발볼이 발목보다 24.6 mm 바깥에 오므로, **shin_out = 0 이면 정답(B)의 무릎도
발끝 선에서 25 mm 안쪽**에 선다. 이 리그에서 무릎이 2·3번째 발허리뼈 머리 선 위에 서는 값은 shin_out ≈ −3.6° 이며,
−4.0° 로 고정해 B 의 오프셋을 **+3.3 mm**(표준 ±10 mm)로 맞췄다. A/B 공통 스탠스이므로 판정에 쓰이지 않는다.

## 자세(메시 실측 · `_qc02.jsonl`)

| 항목 | A KNEE VALGUS | B KNEE TRACKING | 근거 |
|---|---|---|---|
| 전두면 입력 valgus / 대퇴 내회전 / 발 회전 | **10° / 8° / 0°** | 0 / 0 / 0 | standard 02 `a_vs_b` (A 8~12° · 8°) |
| **무릎 간격** | **214.2 mm** | **336.3 mm** | A 가 122 mm 좁다 |
| **무릎 − 발끝 선(2·3번째)** | **−58.2 / −58.7 mm** | **+3.3 / +1.9 mm** | 표준 ±10 mm |
| 대퇴 전두 기울기 | 2.5° | 11.8° | 발끝 선을 따라가지 못하고 안으로 |
| 정강이 전두 기울기 | +4.8° | −4.0° | 발목은 그대로인데 무릎만 들어옴 |
| 무릎 굴곡 | 131.5° | 131.5° | 124~136 |
| 정강이 앞기울기(발목 DF) | 35.8° | 34.2° | 34 (전두 기울기 때문에 ±1.6°) |
| 몸통(어깨선) | 26.8° | 26.8° | 24~38 |
| 고관절 굴곡 | 122.9° | 123.2° | 100~130 |
| 골반 높이 − 무릎 높이 | −41.5 mm | −47.9 mm | −120~0 (딥스쿼트) |
| 골반 뒤쪽(hip_back) | 148.0 mm | 148.0 mm | 85~150 |
| CoM 오프셋(발 중심) | −16.7 mm | −17.5 mm | ±30 |
| 지지면 폭 / 경계 여유 | 277 / **+93.8 mm** | 278 / **+91.0 mm** | ≥ +10 |
| 무팔 CoM 여유 | +66.0 mm | +63.0 mm | ≥ 0 |
| 뒤꿈치 / 앞꿈치 | 2.6 / 2.3 mm | 2.6 / 2.3 mm | 평발(공통) |
| **QC 게이트** | **PASS 25/25** | **PASS 25/25** | 실패 0 · 경고 0 |

→ 이 카드의 변수는 **균형이 아니다**. 둘 다 CoM 이 지지면 안에 넉넉히 남는다(여유 +94 / +91 mm).
다른 것은 무게중심이 아니라 **무릎의 방향**이다.

## 02번 표준 스펙과 다르게 간 곳 (근거)
`exercise_biomechanics_standard.json` 02 의 `standard.side` 모델값은 hip_flexion 117 · knee 122 · torso 30 이다.
그 값을 기하로 풀면 a≈87·b≈35 → **골반이 무릎보다 +13 mm 위, hip_back 161 mm** — `natural_pose_priors.json` 의
`chair_flat_guard`(투명 의자 가드)에 그대로 걸리는 자세다(01 v6 가 반려된 실루엣).
그 priors 파일은 `families.crouch_bilateral.applies_to` 에 **"02 squat_knees" 를 명시**하고 있으므로,
02 도 01 과 같은 딥스쿼트 밴드(골반이 무릎 아래 · 무릎 124~136)를 따른다. 표준의 `a_vs_b` 전두면 값(8~12°·8°)은 그대로 썼다.

## 발 회내(pronation)를 넣지 않은 이유
standard 는 A 에 `foot_pronation_deg 8` 을 적어 두었지만, 강체 발을 5° 돌려 렌더하면 안쪽 날에 서고
바깥 날이 10 mm 뜨는 그림이 되어 **결함으로 읽힌다**(육안 확인 후 폐기). 실제 회내는 발의 아치가 변형되는 것이라
강체 리그로는 표현할 수 없다. 그래서 발 접지는 A/B 동일(평발)로 고정하고 변수를 **무릎 내밈·대퇴 내회전**으로 한정했다.
측정된 '안쪽 발바닥 들뜸'은 두 변형 모두 3.4 mm 로 같다(시트에는 '발 접지(두 변형 공통)'로만 표기).

## 재현
```sh
cd work/avsb/fc02
python3 solve_02.py --probe      # 의도 스펙 → 시상면 1회 + 전두면 A/B → 메시 폐루프 검수 → specs_02.json / _qc02.jsonl
./one.sh 02B front               # Blender 컷 렌더(shots/, _manifest8.jsonl)  태그: front side legs foot hand
./one.sh 02A front               #   (DENOISE=1 이면 OpenImageDenoise — legs 컷은 적용본)
python3 compose8.py              # 시트 + 카드
python3 -m pytest ../shared/tests -q   # 26 passed
```

## 하지 않은 것
- 3D 저장소 PR 푸시/머지 없음(로컬 `gymform3d-archive` 상태만 점검해 보고).
- 03번 이후 착수 없음.
