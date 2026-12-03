# formcheck.ink 01 squat_heels — rev.7 (공용 밸런스 IK)

## 산출물
- `downloads/formcheck_01_squat_heels_v7.png` — 4400×2600 검수 시트
  (좌: 카드 미리보기 / 우: A·B 각 ①손·팔 ②발목 접지 ③전신 측면+CoM 작도 ④전신 정면 ⑤실측+자세 지표
 ⑥CoM 분절 기여 ⑦공용 밸런스 IK 각도 ⑧렌더 전 QC 게이트 25항목)
- `downloads/formcheck_01_squat_heels_v7_card.png` — 1080×1920 카드
- `work/avsb/shared/` — 공용 모듈 8종 + 단위 테스트 26개(`tests/test_balance_ik.py`)

## rev.7 의 차이 — 각도를 저작하지 않는다
rev.6 은 `specs_v6.json` 에 각도(hip 88 · torso 40 · 어깨 80)를 **사람이** 적어 넣었다.
그 값이 "CoM 은 지지면 안, 그런데 실루엣은 의자에 앉은 사람"이었고, 그래서 v6 는 반려됐다.

rev.7 은 입력이 **의도 스펙(`pose_spec/v2`)** 뿐이다.

```json
{"exercise":"squat",
 "env":{"shoes":{"heel_height_mm":0}},
 "task":{"depth":{"type":"hip_below_knee_mm","value":45}},
 "contact_anchors":{"mode":"dual_foot"},
 "rom_constraint":{"overrides":{"ankle_df":34}}}
```

이 스펙에서 `env_model → closure → balance → qc` 가 각도를 푼다.
산출된 각도는 `specs_v7.json` 이며, 손으로 고치지 않는다. 값이 마음에 안 들면
`natural_pose_priors.json` / `env_biomechanics_matrix.json` / 스펙의 제약을 고치고 다시 푼다.

## 공용 파이프라인 (`work/avsb/shared/`)

| 모듈 | 역할 |
|---|---|
| `extract_skeleton.py` | `formcheck_rig_v5.blend` 에서 관절·분절·발 접지 기하를 1회 실측 → `skeleton.json` |
| `skeleton.py` | 해석 골격 — `pose_v4.solve()` 의 회전 D 를 그대로 적용해 렌더와 **같은 몸**을 본다(Blender 불필요) |
| `closure.py` | 접지+깊이 → 2-link 폐쇄(닫힌 식). 배굴곡 요구·수리안·문헌 표 재현 |
| `env_model.py` | 의도 스펙 → `PoseProblem`(DF 가용·ROM·깊이 목표·prior 밴드·지지모드) |
| `balance.py` | 제약 최적화 밸런스 IK — 남은 자유도(몸통·팔)로 CoM 을 맞춘다. 4개 시작점 결정적 패턴서치 |
| `natural_pose_priors.json` | 자연 자세 규칙(밴드·실패 임계·투명 의자 가드·무팔 균형) — 솔버와 QC 가 같은 숫자를 본다 |
| `qc.py` | 렌더 전 100%컷 게이트 — 물리·해부·측정·자연자세 25항목 + 투영 오차 + 무팔 CoM |
| `com_validator.py` | (rev.6) 지지면·CoM 검증기 — qc 가 **확장**해서 쓴다(대체 아님) |

## rev.7 자세(메시 실측)

| 항목 | A (뒤꿈치 들림) | B (평발) | 근거 밴드 |
|---|---|---|---|
| 솔버 각도 hip / shin / torso / arm / elbow / ankle | 93.2 / 40.7 / 32.0 / 48.5 / 15.0 / 25.6 | 97.3 / 34.2 / 31.0 / 49.0 / 15.0 / 0 | — |
| 뒤꿈치 띄움 | **45.6 mm** (좌 45.6 · 우 43.3) | **2.6 mm** (좌 2.6 · 우 3.6) | A 45~55 · B 0~5 |
| 앞꿈치(볼) 띄움 | 5.0 mm | 2.3 mm | — |
| 무릎 굴곡 | 132.7° | 130.5° | 124~136 |
| 정강이 앞기울기 | 40.7° | 34.2° | DF 34 (+뒤꿈치 보너스 13.5°) |
| 상체(어깨선) | 27.7° | 26.8° | 24~38 |
| 고관절 굴곡 | 120.1° | 123.2° | 100~130 |
| **골반 높이 − 무릎 높이** | **−20.8 mm** | **−47.9 mm** | −120~0 (딥스쿼트) |
| **골반 뒤쪽(hip_back)** | **114.0 mm** | **147.5 mm** | 85~150 |
| CoM 오프셋(지지면 기준점) | −4.8 mm | −17.1 mm | ±30 |
| 지지면 폭 / 경계 여유 | 137 / +37.2 mm | 278 / +92.1 mm | ≥ +10 |
| **무팔 CoM 여유**(팔 6.8% 제외) | **+8.5 mm**(경계) | **+64.0 mm** | ≥ 0 |
| QC 게이트 | **PASS** (25/25) | **PASS** (25/25) | — |

v6 와 비교: 골반 +13 mm(무릎과 같은 높이) · hip_back 158 mm · 어깨굴곡 80° → rev.7 은 골반이 무릎보다
48 mm / 21 mm 낮고, 어깨굴곡 49°(직선 뻗기 아님)이며, 팔을 빼고 계산한 CoM 도 지지면 안에 남는다.
A 는 뒤꿈치를 든 만큼 여유가 얇다(+8.5 mm) — 그게 뒤꿈치 들림의 실제 대가다.

## 투명 의자 가드 (이번 rev 의 핵심)
`com_validator` 만 쓰면 v6 자세는 **PASS** 였다(CoM 오프셋 +9.8mm — 지지면 한가운데).
그래서 `qc.py` 에 세 겹을 넣었다. 모두 `natural_pose_priors.json` 수치를 읽는다.

1. **어깨굴곡 밴드** — 이상 35~62°, 82° 초과 또는 (75°↑ & 팔꿈치 10°↓ = 직선 뻗기) → FAIL
2. **복합 가드** — 깊이 요구가 '골반이 무릎 아래'인데 (골반 높이 − 무릎 > −20 mm) 이면서
   hip_back > 145 mm → **FAIL**. 각 항목이 WARN 경계여도 조합은 FAIL(v6 = +13 / 158 → FAIL).
3. **무팔 CoM** — 팔 세 분절을 빼고 재정규화한 CoM 이 지지면 안에 남는가. -25 mm 미만이면 FAIL.
   균형이 '팔 뻗기'에 의존하는 자세만 걸린다(rev.7 B +64 mm · A +8.5 mm — 둘 다 양수).

## 구현 노트(이번에 고친 것)
- `balance.py` — `P4.measure` 참조 미정의(중단 지점) 수리, 중복 FK 제거, 4개 시작점 다중 시작,
  CoM 허용폭을 판정 문턱의 절반으로 조여 **허용폭 끝에 붙는 해**(= 앉은 자세)를 없앰.
- `skeleton.py` — 발 접지점 z 에 발목 높이를 **두 번** 더해 모델의 절대 높이가 렌더보다 123 mm 낮던 버그 수리
  (CoM·각도는 무관했지만 폐루프 대조가 6 mm 로 맞음). 발볼(중족골두)을 접지 평면에 포함해
  뒤꿈치 들림 시 지지면이 64→123 mm 로 실제 메시(≈100 mm)에 근접.
- `closure.py` — `forward()` 가 시상면 투영 길이를 쓰도록 수정(왕복 오차 2.7° → 0.1°),
  `table_check()` 는 표의 단순화(0.42/0.42 · leg_out 0)를 기본값으로 재현(12/12 행 오차 0.0°).
- `qc.py` — 자연자세 규칙 + 투명 의자 가드 + 무팔 CoM + `head` 시선 수평 기본값(−0.90·torso).
- 좌우 발 레벨링 수리(중요) — 메시에서 ankle_R 을 반복 보정하던 루틴이 뒤꿈치 든 자세에서 **발산**해
  A 의 오른 발목이 47.9°까지 올라갔고, **한쪽 뒤꿈치만 9 mm 들린** 자세가 렌더됐다(육안 검수 중 발견).
  → 기울기는 리그 상수(−2°)로 고정하고 높이(shin_R)만 메시에서 맞춘다. 최종 좌우 뒤꿈치
  A 45.6/43.3 mm · B 2.6/3.6 mm. `shared/foot_level.py`(2변수 뉴턴)는 참고용으로 남겼다(불연속 residual 로 불안정).
- `render7.py` — 손 컷 카메라를 손 자신의 축에서 잡음(고정 방향은 엄지가 가려졌다). −30° 틸트가 4개
  손가락+엄지가 분리돼 보이는 각(0/−60/+60 과 비교 실측).

## 재현
```sh
cd work/avsb/fc01
python3 solve_01.py --probe      # 의도 스펙 → 각도 풀기 → 메시 폐루프 검수 → specs_v7.json / _qc7.jsonl
./run_v7.sh 14                   # Blender 컷 렌더(shots7/, _manifest7.jsonl)
python3 compose7.py              # 시트 + 카드
python3 -m pytest ../shared/tests -q   # 26 passed
```

## 하지 않은 것
- 3D 저장소 PR 푸시 없음 · 02번 착수 없음(01번 컨펌 후).
