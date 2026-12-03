# formcheck3d — `@formcheck.ink` 3D 폼 검증 카드 (A vs B) 파이프라인

같은 동작의 **결함형 A / 정상형 B**를 **같은 인체·같은 카메라·같은 조명**에서 렌더해
한 장의 카드로 묶는 포맷이다. 그림은 Blender 리그(`shared/formcheck_rig.blend`, 54본 + 정식 손가락 리그,
매트 그레이 바디)를 **스펙으로 포징**해서 뽑는다 — 이미지 생성 AI 없음, 각도를 손으로 찍지 않음.

한 편의 산출물은 두 가지다.

| 산출물 | 규격 | 내용 |
|---|---|---|
| **검수 시트** | 4400×2600 (편에 따라 높이 조정) | 좌: 카드 미리보기 / 우: A·B 각 컷(접지·확대·전신 측면+CoM 작도·정면·손·기구) + 실측 표 + 솔버 각도 + 렌더 전 QC 게이트 |
| **카드** | 1080×1920 | 인스타 게시용. A/B·정답·한 줄 이유 |

`deliverables/` 에 01~14번의 **최종 승인본(시트·카드)** 과 9장 검수 시트(`00_01_09_tone_unify_sheet.png`)를 넣어 두었다.
(11번은 2026-12-03 v4 — 엄지까지 매트에 눕히고 발등을 세워 발끝 살로 딛는 판. 13 카프 레이즈·14 풀업은 이 PR 에서 추가.)

## 원칙 — 각도를 저작하지 않는다

```
의도 스펙(pose_spec/v2)  →  env_model.resolve  →  balance.solve  →  qc.evaluate  →  렌더  →  시트
   깊이·스탠스·ROM만                남은 자유도로 CoM을 맞춤        렌더 전 100%컷
```

- 스펙에 적는 것은 **의도**(무릎-골반 깊이, 스탠스, ROM 제약)뿐이다. 관절 각도는 솔버가 푼다.
- 값이 마음에 안 들면 각도를 고치는 게 아니라 **priors / env 매트릭스 / 스펙 제약**을 고쳐 다시 푼다.
- 솔버(모델)와 렌더 메시가 **같은 항목·같은 임계**로 판정한다(`qc.evaluate` ↔ 매니페스트 실측).

## 구조

```
formcheck3d/
  shared/                  공용 모듈 (14종 종목이 그대로 쓴다)
  fonts/                   NotoSansKR (OFL) — 카드·시트 타이포
  deliverables/            01~14 최종 시트·카드 PNG
  fc01/ … fc14/            종목별 solve / render / compose + 스펙·README
```

### `shared/` — 공용 모듈

| 모듈 | 역할 |
|---|---|
| `extract_skeleton.py` | 리그 `.blend` 에서 관절·분절·발 접지 기하를 1회 실측 → `skeleton.json` |
| `skeleton.py` | 해석 골격 — 렌더와 **같은 몸**을 Blender 없이 본다(FK 재현) |
| `closure.py` | 접지+깊이 → 2-link 폐쇄해(닫힌 식). 배굴곡 요구·수리안·문헌 표 |
| `env_model.py` | 의도 스펙 → `PoseProblem`(DF 가용·ROM·깊이 목표·prior 밴드·지지모드) |
| `balance.py` | 제약 최적화 밸런스 IK — 남은 자유도(몸통·팔)로 CoM을 맞춘다. 결정적 패턴서치. `ProneGeometry`(아래팔 원뿔 표면) · `SupineGeometry`(5점 접지) 포함 |
| `com_validator.py` | 지지면·CoM 검증기(투영 오차·무팔 CoM) — `qc` 가 확장해서 쓴다 |
| `qc.py` | 렌더 전 100%컷 게이트 — 물리·해부·측정·자연자세 + `prone_checks`(플랭크 21항목) + `hold`(바 검증) |
| `equipment.py` | 바벨·덤벨·벤치·랙·매트 생성기 (`Barbell.hold`, 원판 대칭, 벤치 패드) |
| `grip.py` | 손바닥·손가락 접지 `ground_preset`, 파지 프리셋(`press`·`pull`·`hold`) |
| `pad_contact.py` | 벤치 접촉 압축(등·둔근이 패드에 눌린 양) |
| `spine.py` | 요추/흉추 척추 솔버(굴곡·신전 프로파일) |
| `glute_skin.py` · `glute_squash.py` | 둔근 외피화·시상면 굴곡 드라이버(깊은 힌지에서 공처럼 남지 않게) |
| `body_material.py` · `lighting.py` | 매트 그레이 셰이더 · 3색 코딩 · 스튜디오 조명(좌우 대칭) |
| `prop_ik.py` · `foot_level.py` · `muscle_groups.py` · `overlay_policy.py` | 소품 IK · 발 평탄화 · 근육 그룹 · 주석 레이어 정책 |
| `exercise_biomechanics_standard.json` | **14종 기준표** — 종목별 A/B 정의·허용 밴드·support_mode·CoM 규약 |
| `env_biomechanics_matrix.json` · `natural_pose_priors.json` | 환경(신발·표면) 매트릭스 · 자연 자세 prior 밴드 |
| `formcheck_rig.blend` | 공용 리그 본(37 MB, v3 둔근 + 상체 근육 15종 마스크 · rev.2 매트 그레이) |
| `tests/` | pytest 268항목 — Blender 없이 돈다 |

## 종목별 (01~14 완료)

| # | 종목 | A (결함) / B (정상) | 버전 | 스크립트 | 산출물 |
|---|---|---|---|---|---|
| 01 | 스쿼트 · 뒤꿈치 들림 | HEELS LIFT / FLAT FOOT | v7 | `solve_01.py` → `render7.py` → `compose7.py` | `deliverables/01_*` |
| 02 | 스쿼트 · 무릎 안쪽 모임 | KNEE VALGUS / KNEE TRACKING | v8 | `solve_02.py` → `render8.py` → `compose8.py` | `deliverables/02_*` |
| 03 | 데드리프트 · 허리 말림 셋업 | ROUNDED BACK / NEUTRAL SPINE | v2 | `solve_03.py` → `render03.py` → `compose9.py` | `deliverables/03_*` |
| 04 | 벤치프레스 · 엉덩이 뜸 | HIPS OFF / HIPS DOWN | v3 | `solve_04.py` → `render04.py` → `compose04.py` | `deliverables/04_*` |
| 05 | 오버헤드 프레스 · 허리 젖힘 | RIBS FLARED / RIBS DOWN | v2 | `solve_05b.py` → `render05.py` → `compose05b.py` | `deliverables/05_*` |
| 06 | 플랭크 · 허리 처짐 | HIP SAG / STRAIGHT LINE | v2 | `solve_06.py` → `render06.py` → `compose06.py` | `deliverables/06_*` |
| 07 | 벤트오버 로우 · 몸통 반동 | TORSO SWING / LOCKED HINGE | v1 | `solve_07.py` → `render07.py` → `compose07.py` | `deliverables/07_*` |
| 08 | 바벨 컬 · 팔꿈치 드리프트 | ELBOW DRIFT / ELBOW PINNED | v1 | `solve_08.py` → `render08.py` → `compose08.py` | `deliverables/08_*` |
| 09 | RDL · 무릎 굽힘 과다 | KNEE BEND / HIP HINGE | v1 | `solve_09.py` → `render09.py` → `compose09.py` | `deliverables/09_*` |
| 10 | 런지 · 앞 무릎 앞쏠림 | KNEE PAST TOES / STACKED KNEE | v1 | `render10.py` → `compose10.py` | `deliverables/10_*` |
| 11 | 푸시업 · 허리 처짐 | HIP SAG / STRAIGHT LINE | v1 | `solve_11.py` → `render11.py` → `compose11.py` | `deliverables/11_*` |
| 12 | 힙 쓰러스트 · 갈비 벌어짐 | RIBS FLARED / RIBS DOWN | v1 | `render12.py` → `compose12.py` | `deliverables/12_*` |
| 13 | 카프 레이즈 · 가동범위 부족 | PARTIAL ROM / FULL ROM | v1 | `solve_13.py` → `render13.py` → `compose13.py` | `deliverables/13_*` |
| 14 | 풀업 · 턱이 바 아래 | CHIN BELOW BAR / CHIN OVER BAR | v2 | `solve_14.py` → `render14.py` → `compose14.py` | `deliverables/14_*` |

각 종목 README(`fcNN/README*.md`)에 그 편의 A/B 실측 표·반려 이력·바꾼 공용 모듈이 적혀 있다.
`fcNN/_manifest*.jsonl` 은 렌더 1컷마다 남는 **실측 기록**(접지·CoM·각도·QC 판정)이고,
`fcNN/_qc*.json(l)` 은 솔버 단계 판정 기록이다. 둘 다 시트의 표를 만드는 원본이다.

## 실행

필요: **Blender 4.5.17**(헤드리스) · Python 3 · numpy · Pillow · pytest

```bash
# 0) 공용 테스트 (Blender 불필요)
python3 -m pytest formcheck3d/shared/tests -q        # 179 passed, 1 skipped

# 1) 스펙 풀기 (의도 스펙 → 각도 + 렌더 전 QC)
python3 formcheck3d/fc06/solve_06.py                 # → specs_06.json + _qc06

# 2) 컷 렌더 (Blender) — 종목별 run 스크립트가 A/B × 태그를 순차로 돈다
sh formcheck3d/fc01/run_v7.sh 14                      # 인자 = 샘플 수
sh formcheck3d/fc02/run_v8.sh 16 "front side legs foot hand"
sh formcheck3d/fc03/render_v2.sh                      # 03번 8컷

# 3) 시트 + 카드 합성
python3 formcheck3d/fc06/compose06.py
```

### 환경변수

| 변수 | 기본값 | 의미 |
|---|---|---|
| `BLENDER` | `/workspace/tools/blender-4.5.17-linux-x64/blender` | Blender 실행 파일 |
| `FC_XLIBS` | `/workspace/tools/lib/usr/lib/x86_64-linux-gnu` | Blender 의존 라이브러리 경로 |
| `FC_BLEND` | `shared/formcheck_rig.blend` | 리그 본 |
| `FC_MANIFEST` | `fcNN/_manifest_{variant}.jsonl` | 렌더 기록 위치 |
| `FC_OUT` | `/workspace/downloads` | 시트·카드 출력 위치 |
| `BODY_TONE` | `matte_gray` | 바디 톤 프리셋(`body_material.py`) |

스크립트는 **자기 위치에서 경로를 계산**한다(`__file__` 기준). 저장소를 어디에 클론해도 `formcheck3d/`
구조만 유지되면 그대로 돈다.

## 저장소에 넣지 않는 것

`.gitignore` 로 제외한다 — `fcNN/shots*/`(렌더 PNG), `*.mp4`, `*.blend1`·중간 `.blend` 백업,
`__pycache__/`, `formcheck3d/out/`. 다시 뽑으려면 위 1→2→3 순서로 돌리면 된다.
하이브리드 리그 본(`formcheck_rig_hybrid.blend`, 40 MB)도 넣지 않는다 — 그 테스트 1항목만 skip 된다.

## 남은 과제

1. **10~14번 제작** — 기준표(`exercise_biomechanics_standard.json`)에 A/B 정의는 이미 있다.
   10(런지)·11(푸시업)·12(힙 쓰러스트)·13(카프)·14(풀업). 08·09 는 완료(2026-12-03).
   남은 프록시: 10~14 의 hl 은 아직 Spine01·LeftShoulder 등이다 — 카드 만들 때 전용 마스크로 바꾼다.
2. 04번 A(엉덩이 뜸)·06번 A(허리 처짐)·07번 A-top(몸통 반동)은 **결함형이라 QC 게이트가 그 항목에서 FAIL** 로
   기록된다(예: 04A 벤치 5점 접지 75.9 mm, 06A 몸통선 168.6°). 의도된 대비지만, 정상형(B)은 전 항목 PASS 로
   유지해야 한다.
3. 90° 완전 주먹은 튜브 메시 한계 — 필요해지면 손가락 캡 보강.
