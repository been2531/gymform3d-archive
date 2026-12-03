# formcheck.ink · 전 종목 자세·운동역학 기준표 (MASTER)

> 이 문서는 **생성물**이다. 손으로 고치지 말고 `tools/build_catalog.py`(데이터) 또는 `tools/build_master_md.py`(문서)를 고친 뒤 다시 생성한다.
>
> - 데이터: `shared/exercise_catalog_db.json` (v1.0 · 2026-12-02, 251 KB)
> - 로더·검증기: `shared/pose_catalog.py`
> - 테스트: `shared/tests/test_pose_catalog.py` (24개)

## 0. 기존 자산 감사 (전수 확인)

브리프 1항 — 중복 제작 금지. 기존 파일을 전부 열어 **이미 있는 것 / 빠진 것**을 먼저 확정했다.

| 파일 | 이미 있는 것 | 비어 있거나 틀린 것 |
|---|---|---|
| `exercise_biomechanics_standard.json` | 01~14 각도 range·model, A/B 단일변수, 해부 점등 근거, 출처 46개, `rig_mapping` | 15종 이후 없음 · 패턴 분류·CoM 허용치·기구·그립·hl 이름·카메라·QC 없음 · hl 이 '해부 구조명'이라 char1 버텍스 그룹과 미연결 |
| `env_biomechanics_matrix.json` | 환경·부하 드라이버, 민감도, 닫힌식 표, ROM 한계, 보상맵, `calibration_targets` 6종(01·03·04·10·11·14) | 나머지 29종의 캘리브레이션 목표 없음 · 케이블·머신 물리 없음 · 카드별 그립/기구 스펙 없음 |
| `natural_pose_priors.json` | `crouch_bilateral` family 하나(01·02·09)의 자연자세 밴드 | 힙힌지·런지·앙와위·매달림·머신 family 없음 → 15~35 는 prior 없이 각도만으로 검증해야 함 |
| `HUMAN_POSE_ARCHITECTURE.md` (50 KB) | 리그·솔버·QC 4범주 설계 | 설계 문서라 종목 수치가 없음(값의 원본이 아니다) |
| `equipment.py` | 바벨 3종·플레이트·벤치 2종·랙 2종·풀업바 2종 + 배치·접지·그립점 계산 | 덤벨·케틀벨·케이블 스택·머신 5종(레그프레스/익스텐션/컬/랫풀다운/펙덱) 없음 |
| `grip.py` | 바 그립 접촉 정합(finger joints·metrics·gate), 바 지름별 `DIAM_SCALE` 4값(25/28/29/32 mm) | 덤벨·케틀벨·로프·머신 손잡이 프리셋 없음 |
| `pad_contact.py` | 평면(패드)에 닿는 연부 압축 보정(04 벤치 둔근 21.1 mm 사례) | 무릎 패드·발판 등 다른 접촉면 없음 |
| `balance.py` · `qc.py` · `com_validator.py` | 균형 IK, 25항목 QC 게이트, 지지면·CoM 판정(7모드) | 판정 로직만 있고 종목 데이터는 호출부가 넣는다 → 종목마다 값이 흩어지는 원인 |
| `fc01~fc07/specs_*.json` | 01~07 실제 렌더 값(포즈·카메라·hl·바 위치) | 08 이후 없음 · 파일마다 손입력 · `fc06` 의 hl 이 `RECTUS_ABDOMINIS`(char1 에 없음)로 점등이 무시됨 |
| `gymform3d-archive/tierlist/topics.json` | 15편 등급표 주제(목·수면·어깨 등) | 운동 종목 태그가 없어 이 DB 와 연결되지 않음(다음 확장 지점) |

**결론** — 각도 기준은 01~14 만 있었고, 그마저도 종목 단위로 흩어져 있었으며, 카드 제작에 필요한 나머지 5종 세트(패턴·CoM·기구·그립·hl·카메라·QC)는 어디에도 없었다. 그래서 **기존 14종은 승계하고(중복 저작 금지), 21종을 새로 저작**하는 방식으로 통합했다.

## 1. 한눈 요약

| 항목 | 값 |
|---|---|
| 총 종목 | 35종 (기존 01~14 = 14, 신규 15~35 = 21) |
| A vs B 대비 쌍 | 35쌍 (전 종목) |
| 동작 패턴 | 9종 모두 커버 — bench_supine 3 · bilateral_squat 3 · cable_pull 4 · hanging 4 · hip_hinge 5 · lunge_split 2 · prone 3 · seated_machine 4 · standing 7 |
| 1차·공인 자료 | 83개 (NSCA·ACE·NASM·ExRx 지침 + 논문·연구 19편) |
| 측정 항목 사전 | 71개 (단위·물리 허용범위 포함) |
| 근거 등급 분포 | inherited 57 · estimated 39 · consensus 27 · measured 16 · derived 11 |
| char1 버텍스 그룹 | 93개 (161234정점) — hl 이름 전수 검증 통과 |
| pytest | `shared/tests` 전체 204 passed (카탈로그 24 포함) |
| 기존 자산 재사용 | 01~14 각도표·출처 46개 승계(중복 저작 0), 21종만 신규 저작 |

### 왜 이 DB인가

`@formcheck.ink` 카드 한 장은 결국 **같은 몸을 같은 각도로 세우고, 한 변수만 바꿔** 보여주는 일이다. 지금까지 그 기준이 `exercise_biomechanics_standard.json`(01~14 각도) · `env_biomechanics_matrix.json`(환경→자세) · `natural_pose_priors.json`(자연자세 임계) · 각 fc 폴더의 `specs_XX.json`(그때그때 손으로 적은 값)에 흩어져 있었다. 이 카탈로그는 그 위에 **종목 단위로 한 줄씩** 정리한 것이고, 없던 것(패턴 분류·CoM/접촉 기준·기구·그립·hl·카메라·QC)을 같은 자리에 채운다. 01~14 는 기존 수치를 **그대로 승계**하고(테스트가 일치를 감시), 15~35 는 논문·기관 지침으로 새로 저작했다.

## 2. 쓰는 법

```bash
cd work/avsb
python3 shared/pose_catalog.py --check              # 전수 검증 (문제 있으면 exit 1)
python3 shared/pose_catalog.py --coverage           # 커버리지
python3 shared/pose_catalog.py --show chin_up       # 한 종목 A/B·CoM·hl
python3 shared/tools/build_catalog.py               # DB 재생성
python3 shared/tools/build_master_md.py             # 이 문서 재생성
python3 -m pytest shared/tests -q                   # 204 tests
```

```python
import pose_catalog as PC
cat = PC.load()
ex  = cat.get("chin_up")            # 또는 cat.by_no("15")
hl  = PC.hl_for(cat, "chin_up", "A")   # {'red': ['Spine01', ...], 'green': []}  (char1 실존 이름만)
ang = PC.angles(cat, "chin_up", "B")   # 표준값 + B 오버라이드
com = PC.support_spec(cat, "chin_up")  # com_validator.evaluate 에 그대로
spec = PC.pose_spec(cat, "chin_up", "B")  # 렌더 스펙 최소 묶음
```

## 3. 패턴 커버리지

| pattern | 의미 | 종목 수 | 종목 | 기본 지지모드 |
|---|---|---|---|---|
| standing | 선 자세 | 7 | 05, 08, 13, 21, 28, 30, 34 | dual_foot |
| bilateral_squat | 양발 스쿼트 | 3 | 01, 02, 33 | dual_foot |
| hip_hinge | 힙 힌지 | 5 | 03, 07, 09, 23, 32 | dual_foot |
| lunge_split | 스플릿·런지 | 2 | 10, 24 | split_stance |
| bench_supine | 앙와위·벤치 | 3 | 04, 12, 18 | bench_5pt |
| prone | 엎드림·4점 지지 | 3 | 06, 11, 27 | four_point |
| seated_machine | 앉은 머신 | 4 | 16, 25, 26, 35 | seat |
| hanging | 매달림·봉 지지 | 4 | 14, 15, 19, 31 | hang |
| cable_pull | 케이블 견인 | 4 | 17, 20, 22, 29 | dual_foot |

## 4. 종목 마스터 표

| no | key | 종목 | 패턴 | A vs B 변수 | 지지 | A red | B green | 자료 |
|---|---|---|---|---|---|---|---|---|
| 01 | squat_heels | 스쿼트 | bilateral_squat | heel_contact (발바닥 접지) | dual_foot | Left_PATELLAR, Right_PATELLAR, Left_ACHILLES … | Left_QUADS, Right_QUADS, GLUTES | 10 |
| 02 | squat_knees | 스쿼트 | bilateral_squat | knee_valgus_deg (전두면 대퇴 내전/내회전) | dual_foot | Left_ADDUCTORS, Right_ADDUCTORS, Left_KNEE … | Left_QUADS, Right_QUADS, GLUTES | 3 |
| 03 | deadlift_setup | 데드리프트 | hip_hinge | lumbar_flexion_deg (허리 3분절 굽힘) | dual_foot | ERECTOR_SPINAE | GLUTES, Left_HAMSTRINGS, Right_HAMSTRINGS | 4 |
| 04 | bench_press | 벤치프레스 | bench_supine | hip_contact (엉덩이-벤치 접촉) | bench_5pt | ERECTOR_SPINAE | PECS_STERNAL, DELT_ANT, TRICEPS | 4 |
| 05 | overhead_press | 오버헤드 프레스 | standing | rib_flare / lumbar_extension | dual_foot | ERECTOR_SPINAE, CORE | DELT_ANT, DELT_LAT, TRICEPS | 3 |
| 06 | plank_hold | 플랭크 | prone | hip_sag_deg (몸통 정렬) | four_point | ERECTOR_SPINAE, CORE | CORE, GLUTES | 2 |
| 07 | bent_row | 벤트오버 로우 | hip_hinge | torso_angle_change_per_rep (반동) | dual_foot | ERECTOR_SPINAE, GLUTES | LATS, TRAPS_MID_LOW, RHOMBOIDS … | 3 |
| 08 | curl_stand | 바벨 컬 | standing | shoulder_flexion_deg (팔꿈치가 앞으로 나가는가) | dual_foot | DELT_ANT | BICEPS | 3 |
| 09 | rdl_hinge | 루마니안 데드리프트 | hip_hinge | knee_flexion_deg (힙 힌지 vs 스쿼트) | dual_foot | Left_QUADS, Right_QUADS | Left_HAMSTRINGS, Right_HAMSTRINGS, GLUTES | 3 |
| 10 | lunge_step | 런지 | lunge_split | front_knee_forward_translation (앞 무릎의 앞 이동) | split_stance | Left_PATELLAR, Right_PATELLAR, Left_KNEE … | Left_QUADS, Right_QUADS, GLUTES | 2 |
| 11 | pushup_rep | 푸시업 | prone | hip_sag_deg | four_point | ERECTOR_SPINAE, CORE | LeftShoulder, RightShoulder, LeftArm … | 2 |
| 12 | hip_thrust | 힙 쓰러스트 | bench_supine | rib_flare / lumbar_extension at lockout | bench_5pt | ERECTOR_SPINAE | GLUTES, Left_HAMSTRINGS, Right_HAMSTRINGS | 3 |
| 13 | calf_raise | 카프 레이즈 | standing | plantarflexion_range (끝 범위 도달 여부) | forefoot | Left_ACHILLES, Right_ACHILLES, Left_CALF … | Left_CALF, Right_CALF | 3 |
| 14 | pullup_top | 풀업 | hanging | top_range (끝 범위 도달 여부) | hang | Spine01, LeftArm, RightArm | Spine01, Spine02, LeftArm … | 3 |
| 15 | chin_up | 친업 | hanging | top_range | hang | Spine01, LeftArm, RightArm | Spine, Spine01, Spine02 … | 4 |
| 16 | lat_pulldown | 랫풀다운 | seated_machine | torso_lean | seat | ERECTOR_SPINAE, CORE | Spine01, Spine02, LeftArm … | 3 |
| 17 | seated_cable_row | 시티드 케이블 로우 | cable_pull | torso_swing | seat | ERECTOR_SPINAE, GLUTES | Spine01, Spine02, LeftArm … | 3 |
| 18 | incline_db_press | 인클라인 덤벨 프레스 | bench_supine | elbow_flare | bench_5pt | LeftShoulder, RightShoulder | LeftShoulder, RightShoulder, LeftArm … | 3 |
| 19 | chest_dip | 딥스 | hanging | elbow_flare + shoulder_shrug | hang | LeftShoulder, RightShoulder | LeftShoulder, RightShoulder, LeftArm … | 3 |
| 20 | cable_fly | 케이블 플라이 | cable_pull | elbow_bend | dual_foot | LeftArm, RightArm, LeftShoulder … | LeftShoulder, RightShoulder | 2 |
| 21 | lateral_raise | 사이드 레터럴 레이즈 | standing | humeral_rotation + shrug | dual_foot | neck, LeftShoulder, RightShoulder | LeftShoulder, RightShoulder | 3 |
| 22 | face_pull | 페이스풀 | cable_pull | pull_height + external_rotation | dual_foot | neck, LeftShoulder, RightShoulder | Spine, Spine01, LeftShoulder … | 3 |
| 23 | sumo_deadlift | 스모 데드리프트 | hip_hinge | stance_width + toe_out | dual_foot | ERECTOR_SPINAE, Left_HIP, Right_HIP | GLUTES, Left_ADDUCTORS, Right_ADDUCTORS | 3 |
| 24 | bulgarian_split_squat | 불가리안 스플릿 스쿼트 | lunge_split | front_shin_incline | split_stance | Left_PATELLAR, Right_PATELLAR, Left_KNEE … | Left_QUADS, GLUTES | 4 |
| 25 | leg_press | 레그프레스 | seated_machine | pelvic_tuck | seat | ERECTOR_SPINAE, Left_HIP, Right_HIP | Left_QUADS, Right_QUADS, GLUTES | 3 |
| 26 | leg_extension | 레그 익스텐션 | seated_machine | hip_lift | seat | Left_KNEE, Right_KNEE | Left_QUADS, Right_QUADS | 3 |
| 27 | leg_curl | 레그 컬 | prone | hip_flexion + lumbar_extension | seat | ERECTOR_SPINAE, Left_HIP, Right_HIP | Left_HAMSTRINGS, Right_HAMSTRINGS | 2 |
| 28 | db_curl | 덤벨 컬 | standing | torso_swing | dual_foot | LeftShoulder, RightShoulder, Spine | LeftArm, RightArm | 3 |
| 29 | triceps_pushdown | 트라이셉스 푸시다운 | cable_pull | upper_arm_drift | dual_foot | LeftShoulder, RightShoulder, Spine | LeftArm, RightArm | 2 |
| 30 | overhead_triceps_ext | 오버헤드 트라이셉스 익스텐션 | standing | elbow_flare + rib_flare | dual_foot | LeftShoulder, RightShoulder, ERECTOR_SPINAE | LeftArm, RightArm | 2 |
| 31 | hanging_leg_raise | 행잉 레그레이즈 | hanging | pelvic_tilt | hang | Left_HIP, Right_HIP, ERECTOR_SPINAE | CORE | 3 |
| 32 | kettlebell_swing | 케틀벨 스윙 | hip_hinge | hinge_vs_squat | dual_foot | Left_QUADS, Right_QUADS, ERECTOR_SPINAE | GLUTES, Left_HAMSTRINGS, Right_HAMSTRINGS | 2 |
| 33 | front_squat | 프론트 스쿼트 | bilateral_squat | elbow_height | dual_foot | Left_PATELLAR, Right_PATELLAR, ERECTOR_SPINAE | Left_QUADS, Right_QUADS | 4 |
| 34 | rear_delt_fly | 벤트오버 리버스 플라이 | standing | torso_rise | dual_foot | neck, LeftShoulder, RightShoulder | LeftShoulder, RightShoulder, Spine01 | 3 |
| 35 | pec_deck | 펙덱 플라이 | seated_machine | arm_height | seat | LeftShoulder, RightShoulder | LeftShoulder, RightShoulder, LeftArm … | 3 |

## 5. 측정표 (A vs B 실제 수치)

각 종목의 `variable_keys` 와 그 종목의 대표 각도를 그대로 옮겼다. 단위는 사전(`measures`) 기준. A/B 는 **선언된 변수만** 다르고 나머지는 카드에서 동일하게 유지된다(테스트가 강제).

> 값은 **좌우 대칭** 기준이다. 좌우 차이는 `skeleton.json.asym_mm`·qc 발 레벨 항목이 따로 보고, 비대칭 카드는 `_L`/`_R` 접미 항목을 같은 단위로 추가해 만든다.

**01 squat_heels — 스쿼트 · 뒤꿈치 들림**  
변수: heel_contact (발바닥 접지) — 뒤꿈치가 지면에서 뜨는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| ankle_spec_deg | 28° | 0° | 리그 스펙용 발 월드 피치(0=발바닥 평행, +=뒤꿈치 들림) |
| com_offset_mm | 8.4 mm | 9.8 mm | CoM 수직투영의 기준점 대비 AP 오프셋(+앞) |
| heel_contact_mm | 45 mm (40~50) | 2.5 mm (0~5) | 뒤꿈치가 지면에서 뜬 높이 |
| shin_incline_deg | 36° | 33° | 정강이의 수직 대비 앞기울기(+앞) |
| support_margin_mm | 44 mm | 121 mm | CoM 투영에서 지지면 경계까지 여유 |
| support_span_mm | 108 mm | 278 mm | 접지면 앞뒤 길이 |
| torso_incline_deg | — | 표준 35° (35~45) | 정강이(33~36°)와 평행하거나 약간 더 숙인 값. rev.5의 30°(어깨선 실측 22°)는 무게중심이 발 뒤로 빠져 물리… |
| hip_flexion_deg | — | 표준 122° (100~125) | NSCA: 평행까지 최소 100°. rev.6 모델 122°에서 고관절이 무릎 높이. |
| knee_flexion_deg | — | 표준 120° (110~135) | Straub & Powers 2024 deep 110~135°. (rev.5까지 시트 표기가 180-각으로 뒤집혀 있었음 — … |

**02 squat_knees — 스쿼트 · 무릎 안쪽 모임**  
변수: knee_valgus_deg (전두면 대퇴 내전/내회전)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| femur_internal_rotation_deg | 8° | 0° | 대퇴 내회전 |
| foot_pronation_deg | 8° | 0° | 발 과회내 |
| valgus_deg | 10° (8~12) | -1.5° (-3~0) | 무릎 안쪽 모임(전두면, −=바깥/varus) |
| torso_incline_deg | — | 표준 30° (20~35) | legacy 승계 |
| hip_flexion_deg | — | 표준 117° (100~120) | legacy 승계 |
| knee_flexion_deg | — | 표준 122° (110~130) | legacy 승계 |

**03 deadlift_setup — 데드리프트 · 허리 말림 셋업**  
변수: lumbar_flexion_deg (허리 3분절 굽힘)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| lumbar_flexion_deg | 14° (12~16) | 1° (0~2) | 요추 굴곡(중립 대비) |
| torso_incline_deg | — | 표준 45° (40~55) | Iowa State: back stabilized at about 45° to the floor; ExRx: shoulders… |
| shin_incline_deg | — | 표준 2° (-2~5) | legacy 승계 |
| hip_flexion_deg | — | 표준 112° (100~125) | legacy 승계 |

**04 bench_press — 벤치프레스 · 엉덩이 뜸**  
변수: hip_contact (엉덩이-벤치 접촉)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| hip_lift_deg | 14° (12~16) | 1° (0~2) | 엉덩이가 지지면에서 들린 회전량 |
| lumbar_extension_delta_deg | 14° | — | 반복 중 요추 신전 변화 |
| upper_arm_abduction_deg | — | 표준 55° (45~70) | ExRx: 45~70° (Zatsiorsky 65~90°); Stronger by Science 45~60°. |
| elbow_flexion_bottom_deg | — | 표준 90° (80~100) | legacy 승계 |
| lumbar_extension_deg | — | 표준 10° (5~15) | 자연스러운 아치. 파워리프팅식 과신전은 별개. |

**05 overhead_press — 오버헤드 프레스 · 허리 젖힘**  
변수: rib_flare / lumbar_extension

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| lumbar_extension_deg | -8° (-10~-6) | 1.5° (0~3) | 요추 신전(중립 대비) |
| torso_incline_deg | — | 표준 2° (-5~5) | legacy 승계 |
| elbow_flexion_bottom_deg | — | 표준 80° (70~90) | legacy 승계 |

**06 plank_hold — 플랭크 · 허리 처짐**  
변수: hip_sag_deg (몸통 정렬)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| body_line_deg | 165° | 180° | 머리–골반–발목 선의 각(180=일직선) |
| hips_flexion_delta_deg | -15° | — | 반복 중 골반 굴곡 변화 |
| elbow_flexion_deg | — | 표준 90° (85~95) | legacy 승계 |
| shoulder_flexion_deg | — | 표준 90° (85~95) | legacy 승계 |

**07 bent_row — 벤트오버 로우 · 몸통 반동**  
변수: torso_angle_change_per_rep (반동)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| hip_extension_delta_deg | 16° (14~18) | 1.5° (0~3) | 반복 중 고관절 신전 변화(반동) |
| torso_incline_from_horizontal_deg | — | 표준 40° (0~45) | ExRx/Hercules: 45°~평행. ISSA: 수평에서 15~45° 위. |
| knee_flexion_deg | — | 표준 22° (15~30) | legacy 승계 |
| elbow_flexion_top_deg | — | 표준 100° (90~110) | legacy 승계 |

**08 curl_stand — 바벨 컬 · 팔꿈치 드리프트**  
변수: shoulder_flexion_deg (팔꿈치가 앞으로 나가는가)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| shoulder_flexion_deg | 31.5° (28~35) | 5.5° (3~8) | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| elbow_flexion_top_deg | — | 표준 135° (130~145) | legacy 승계 |
| elbow_flexion_bottom_deg | — | 표준 5° (0~10) | legacy 승계 |
| trunk_sway_deg | — | 표준 0° (0~3) | legacy 승계 |

**09 rdl_hinge — 루마니안 데드리프트 · 무릎 굽힘 과다**  
변수: knee_flexion_deg (힙 힌지 vs 스쿼트)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| hip_travel_back_mm | 55 mm (40~70) | 180 mm (150~210) | 고관절이 발목보다 뒤로 간 거리 |
| knee_flexion_deg | 45° (40~50) | 18.5° (15~22) | 넙다리–정강이 사이 각(0=완전 신전) |
| torso_incline_deg | — | 표준 78° (70~85) | ExRx: 최저점에서 등이 거의 수평. NSCA: 바를 경골조면까지. |
| hip_flexion_deg | — | 표준 100° (90~110) | legacy 승계 |
| bar_to_leg_mm | — | 표준 5 mm (0~20) | legacy 승계 |

**10 lunge_step — 런지 · 앞 무릎 앞쏠림**  
변수: front_knee_forward_translation (앞 무릎의 앞 이동)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| depth_delta_mm | 60 mm (50~70) | — | 깊이 변화량 |
| front_shin_incline_deg | 31.5° (28~35) | 2.5° (0~5) | 스플릿 스탠스 앞 정강이의 수직 대비 앞기울기 |
| front_knee_flexion_deg | — | 표준 90° (85~95) | legacy 승계 |
| back_knee_flexion_deg | — | 표준 90° (85~95) | legacy 승계 |
| torso_incline_deg | — | 표준 5° (0~10) | legacy 승계 |

**11 pushup_rep — 푸시업 · 허리 처짐**  
변수: hip_sag_deg

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| body_line_deg | 166° | 180° | 머리–골반–발목 선의 각(180=일직선) |
| elbow_flexion_bottom_deg | — | 표준 90° (85~95) | legacy 승계 |
| shoulder_flexion_deg | — | 표준 85° (75~90) | legacy 승계 |

**12 hip_thrust — 힙 쓰러스트 · 갈비 벌어짐**  
변수: rib_flare / lumbar_extension at lockout

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| lumbar_extension_deg | -12° (-14~-10) | 1° (0~2) | 요추 신전(중립 대비) |
| shin_incline_top_deg | — | 표준 0° (-5~5) | Contreras: 정강이 수직. |
| torso_incline_top_deg | — | 표준 90° (85~95) | 끝 자세에서 몸통이 바닥과 평행. |
| hip_extension_deg | — | 표준 0° (0~5) | legacy 승계 |

**13 calf_raise — 카프 레이즈 · 가동범위 부족**  
변수: plantarflexion_range (끝 범위 도달 여부)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| heel_height_mm | 11 mm (8~14) | 60 mm (50~70) | 카프 레이즈 상단 뒤꿈치 높이 |
| plantarflexion_top_deg | 6° (4~8) | 41.5° (38~45) | 카프 레이즈 상단 발목 저측굴곡 |
| knee_flexion_deg | — | 표준 2° (0~5) | legacy 승계 |
| dorsiflexion_bottom_deg | — | 표준 15° (10~20) | 아래 범위에서 뒤꿈치가 발끝보다 낮게(발등 쪽으로) 내려간다. |

**14 pullup_top — 풀업 · 턱이 바 아래**  
변수: top_range (끝 범위 도달 여부)

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| chin_to_bar_mm | -100 mm (-120~-80) | 40 mm (20~60) | 턱과 바 사이 수직 거리(+턱이 위) |
| top_elbow_deg | 120° (115~125) | 90° (85~95) | 풀업/친업 상단 팔꿈치 굴곡 |
| dead_hang_elbow_deg | — | 표준 0° (0~5) | legacy 승계 |

**15 chin_up — 친업 · 가동범위 부족**  
변수: top_range — 상단에서 턱이 바를 넘는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| elbow_flexion_top_deg | 95° | 40° | 수축 끝 팔꿈치 굴곡 |
| chin_to_bar_mm | -70 mm | 30 mm | 턱과 바 사이 수직 거리(+턱이 위) |
| dead_hang_elbow_deg | — | 표준 5° (0~10) | 바닥에서 팔을 끝까지 편다. 팔꿈치가 살짝 굽은 채 시작하면 범위가 줄어든다. |
| shoulder_flexion_deg | — | 표준 172° (160~180) | 데드행에서 상완이 머리 위(180°)에 가깝다. 계산: 상완-몸통 각. |
| shoulder_elevation_mm | — | 표준 10 mm (-15~20) | 데드행에서 견갑이 몸무게로 당겨져 +10 mm, 상단에서 −10 mm. 실측표 없음(모델 값). |

**16 lat_pulldown — 랫풀다운 · 몸통 젖힘**  
변수: torso_lean — 몸통을 뒤로 눕히는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| torso_incline_deg | 40° | 12° | 골반→어깨 선의 수직 대비 앞숙임 |
| lumbar_extension_deg | 20° | 3° | 요추 신전(중립 대비) |
| elbow_flexion_top_deg | — | 표준 70° (60~80) | 바가 쇄골 아래에 오면 전완이 수직에서 30° 안쪽. |
| shoulder_abduction_deg | — | 표준 65° (55~75) | 그립 1.5× 견봉간에서 상완 외전 60~70° 는 기하 추정. Andersen 2014 는 그립 폭별 활성 차이가 없다는 것… |

**17 seated_cable_row — 시티드 케이블 로우 · 몸통 반동**  
변수: torso_swing — 몸통으로 당기는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| torso_incline_deg | 35° | 5° | 골반→어깨 선의 수직 대비 앞숙임 |
| lumbar_flexion_deg | 15° | 0° | 요추 굴곡(중립 대비) |
| hip_flexion_deg | — | 표준 90° (85~95) | 앉은 자세에서 골반-넙다리 90° — 기구 형상에서 정한 모델 값. |
| knee_flexion_deg | — | 표준 90° (80~100) | 발판 거리에 따른 모델 값. |
| elbow_flexion_top_deg | — | 표준 110° (100~120) | 핸들이 복부에 오면 팔꿈치가 몸통 뒤로 20~30°. |

**18 incline_db_press — 인클라인 덤벨 프레스 · 팔꿈치 벌림**  
변수: elbow_flare — 팔꿈치를 몸통에서 얼마나 벌리는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| upper_arm_abduction_deg | 90° | 50° | 몸통 기준 상완 외전(누운 자세의 팔꿈치 벌림) |
| shoulder_elevation_mm | 12 mm | 0 mm | 견갑 거상(+=으쓱, −=하강) |
| bench_incline_deg | — | 표준 30° (25~35) | 30°에서 대흉근 상부 활성이 최대. 45° 이상은 전면 삼각근이 우세해진다. |
| elbow_flexion_bottom_deg | — | 표준 90° (85~100) | 덤벨이 가슴 옆에 올 때. |
| lumbar_extension_deg | — | 표준 10° (5~15) | 자연스러운 아치는 허용, 과신전은 금지. |

**19 chest_dip — 딥스 · 팔꿈치 벌림**  
변수: elbow_flare + shoulder_shrug — 팔꿈치를 벌리고 어깨를 으쓱하는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| upper_arm_abduction_deg | 85° | 42° | 몸통 기준 상완 외전(누운 자세의 팔꿈치 벌림) |
| shoulder_elevation_mm | 12 mm | -10 mm | 견갑 거상(+=으쓱, −=하강) |
| torso_incline_deg | — | 표준 30° (25~35) | 몸통을 세울수록 삼두, 기울일수록 대흉근. 카드의 '가슴 딥스'는 30°. |
| elbow_flexion_bottom_deg | — | 표준 90° (85~100) | 상완이 수평이 되는 깊이. |

**20 cable_fly — 케이블 플라이 · 팔꿈치 굽힘 과다**  
변수: elbow_bend — 팔꿈치를 굽혀 프레스로 바꾸는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| elbow_flexion_deg | 85° | 15° | 위팔–아래팔 사이 각(0=완전 신전) |
| shoulder_horizontal_abduction_deg | 110° | 90° | 수평면 어깨 외전(가슴 앞 벌림) |
| shoulder_flexion_deg | — | 표준 70° (60~75) | 손이 가슴 높이. |
| torso_incline_deg | — | 표준 4° (0~8) | 몸통 반동 없이. |

**21 lateral_raise — 사이드 레터럴 레이즈 · 엄지 아래 + 으쓱**  
변수: humeral_rotation + shrug — 엄지를 아래로 돌리고 어깨를 으쓱하는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| humeral_rotation_deg | 35° | 0° | 상완 회전(+=내회전·엄지 아래) |
| shoulder_elevation_mm | 12 mm | -4 mm | 견갑 거상(+=으쓱, −=하강) |
| shoulder_abduction_deg | 105° | 85° | 어깨 외전(0=몸통에 붙음) |
| elbow_flexion_deg | — | 표준 15° (10~20) | 팔꿈치 살짝 굽힘 고정. |

**22 face_pull — 페이스풀 · 어깨 외회전 없음**  
변수: pull_height + external_rotation — 어디로 당기고 외회전으로 끝내는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| shoulder_flexion_deg | 55° | 90° | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| elbow_flexion_deg | 60° | 100° | 위팔–아래팔 사이 각(0=완전 신전) |
| shoulder_external_rotation_deg | 20° | 80° | 어깨 외회전 |
| torso_incline_deg | — | 표준 2° (0~6) | 몸통 반동 없이. |

**23 sumo_deadlift — 스모 데드리프트 · 좁은 스탠스**  
변수: stance_width + toe_out — 스모 스탠스를 만드는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| stance_width_mm | 320 mm | 700 mm | 양발 중심 사이 거리 |
| foot_yaw_deg | 14° | 42° | 발끝 벌림(+바깥) |
| grip_width_mm | — | 표준 470 mm (430~510) | 실측 47±4 cm(컨벤셔널 55±10 cm보다 좁다). |
| torso_incline_deg | — | 표준 40° (35~45) | 논문은 '스모가 컨벤셔널보다 몸통이 5~10° 더 수직'만 보고한다. 컨벤셔널 45° 기준으로 35~40°를 계산한 값. |
| hip_flexion_deg | — | 표준 105° (95~115) | 넙다리가 컨벤셔널보다 11~16° 더 수평. |

**24 bulgarian_split_squat — 불가리안 스플릿 스쿼트 · 앞 정강이 쏠림**  
변수: front_shin_incline — 앞 정강이가 앞으로 쏠리는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| front_shin_incline_deg | 35° | 15° | 스플릿 스탠스 앞 정강이의 수직 대비 앞기울기 |
| knee_to_toe_mm | 60 mm | 10 mm | 무릎이 발끝 선보다 앞(+) 또는 뒤(−) |
| front_knee_flexion_deg | — | 표준 95° (85~105) | 연구는 뒷무릎 100~110°만 규정한다. 그 깊이에서 앞무릎 85~105°는 2-link 기하 계산값. |
| back_knee_flexion_deg | — | 표준 105° (95~115) | 뒷무릎을 바닥까지. |
| torso_incline_deg | — | 표준 12° (8~15) | 몸통 40° 굴곡은 둔근·대퇴이두를 더 쓴다. 기본 카드는 12°. |

**25 leg_press — 레그프레스 · 골반 들림**  
변수: pelvic_tuck — 깊이를 위해 골반을 말아 올리는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| pelvic_tilt_deg | -20° | 0° | 골반 경사(+=전방, −=후방) |
| knee_flexion_bottom_deg | 115° | 90° | 최저점에서의 무릎 굴곡 |
| hip_flexion_deg | — | 표준 105° (95~115) | 슬레드 45° 기하에서 계산. |
| ankle_dorsiflexion_deg | — | 표준 15° (10~20) | 발판 각에 따른 모델 값. |

**26 leg_extension — 레그 익스텐션 · 엉덩이 들림**  
변수: hip_lift — 엉덩이를 들어 반동을 쓰는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| hip_lift_deg | 15° | 0° | 엉덩이가 지지면에서 들린 회전량 |
| trunk_sway_deg | 12° | 0° | 몸통 반동(수직 대비 흔들림) |
| knee_flexion_deg | — | 표준 90° (85~95) | 시작은 무릎 90°. |
| hip_flexion_deg | — | 표준 90° (85~95) | 앉은 자세 90° — 의자/시트 형상에서 정한 모델 값. |

**27 leg_curl — 레그 컬 · 엉덩이 들림**  
변수: hip_flexion + lumbar_extension — 엉덩이를 들고 허리를 젖히는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| hip_flexion_deg | 25° | 5° | 몸통 축과 넙다리 폄선 사이 각(0=선 자세) |
| lumbar_extension_deg | 18° | 3° | 요추 신전(중립 대비) |
| knee_flexion_top_deg | — | 표준 100° (90~110) | 패드가 둔근에 닿기 직전. |
| pelvic_tilt_deg | — | 표준 0° (-5~5) | 골반 중립. |

**28 db_curl — 덤벨 컬 · 몸통 반동**  
변수: torso_swing — 몸통을 젖혀 반동을 쓰는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| trunk_sway_deg | 12° | 0° | 몸통 반동(수직 대비 흔들림) |
| shoulder_flexion_deg | 25° | 2° | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| elbow_flexion_top_deg | — | 표준 135° (125~145) | 전완이 위팔에 닿기 직전. |
| forearm_supination_deg | — | 표준 80° (60~90) | 상단에서 회외. |

**29 triceps_pushdown — 트라이셉스 푸시다운 · 팔꿈치 뒤로 밀림**  
변수: upper_arm_drift — 상완이 뒤로 밀리며 어깨가 개입하는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| shoulder_flexion_deg | 25° | 0° | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| torso_incline_deg | 20° | 8° | 골반→어깨 선의 수직 대비 앞숙임 |
| elbow_flexion_deg | — | 표준 5° (0~10) | 끝에서 완전 신전(0~10°). |
| elbow_flexion_bottom_deg | — | 표준 90° (80~100) | 시작은 90° — Maeo 2022 의 학습 범위와 같다. |

**30 overhead_triceps_ext — 오버헤드 트라이셉스 익스텐션 · 팔꿈치 벌림**  
변수: elbow_flare + rib_flare — 팔꿈치를 벌리고 허리를 젖히는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| upper_arm_abduction_deg | 45° | 15° | 몸통 기준 상완 외전(누운 자세의 팔꿈치 벌림) |
| lumbar_extension_deg | 20° | 2° | 요추 신전(중립 대비) |
| shoulder_flexion_deg | — | 표준 172° (165~180) | Maeo 2022 의 오버헤드 조건 = 어깨 180° 굴곡. 이 자세에서 장두가 가장 길다. |
| elbow_flexion_bottom_deg | — | 표준 120° (100~130) | 학습 범위 90→0° 중 이완 끝 120°까지 허용. |

**31 hanging_leg_raise — 행잉 레그레이즈 · 골반 말림 없음**  
변수: pelvic_tilt — 골반을 말아 복부로 끝내는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| pelvic_tilt_deg | 8° | -20° | 골반 경사(+=전방, −=후방) |
| hip_flexion_deg | 60° | 90° | 몸통 축과 넙다리 폄선 사이 각(0=선 자세) |
| trunk_sway_deg | 12° | 0° | 몸통 반동(수직 대비 흔들림) |
| shoulder_flexion_deg | — | 표준 172° (160~180) | 매달린 팔 각도 — 중력 방향에서 정한 모델 값. |

**32 kettlebell_swing — 케틀벨 스윙 · 스쿼트 스윙**  
변수: hinge_vs_squat — 깊은 무릎 굽힘(스쿼트)으로 들고, 팔로 올리는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| knee_flexion_deg | 80° | 32° | 넙다리–정강이 사이 각(0=완전 신전) |
| torso_incline_deg | 25° | 62° | 골반→어깨 선의 수직 대비 앞숙임 |
| hip_flexion_deg | — | 표준 92° (85~100) | 몸통 62°+대퇴 30° 수준에서 계산. |
| elbow_flexion_deg | — | 표준 3° (0~10) | McGill 2012 는 스윙 내내 팔꿈치·손목을 곧게 유지. |
| shoulder_flexion_deg | — | 표준 28° (20~35) | 하단에서 팔이 뒤로, 상단에서 어깨 높이. |

**33 front_squat — 프론트 스쿼트 · 팔꿈치 하강**  
변수: elbow_height — 팔꿈치가 떨어져 바가 굴러가는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| shoulder_flexion_deg | 45° | 92° | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| heel_contact_mm | 35 mm | 1 mm | 뒤꿈치가 지면에서 뜬 높이 |
| torso_incline_deg | 35° | 18° | 골반→어깨 선의 수직 대비 앞숙임 |
| elbow_flexion_deg | — | 표준 120° (110~130) | 랙 자세. |
| hip_flexion_deg | — | 표준 115° (105~125) | 깊이 110~135° 무릎 굴곡과 짝. |
| knee_flexion_deg | — | 표준 120° (110~130) | 깊은 스쿼트 구간. |

**34 rear_delt_fly — 벤트오버 리버스 플라이 · 몸통 들림**  
변수: torso_rise — 몸통을 들며 반동을 쓰는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| torso_incline_from_horizontal_deg | 15° | 45° | 몸통이 수평에서 든 각(90=직립) |
| shoulder_elevation_mm | 12 mm | -2 mm | 견갑 거상(+=으쓱, −=하강) |
| knee_flexion_deg | — | 표준 22° (15~30) | 힙 힌지 자세 유지. |
| shoulder_abduction_deg | — | 표준 80° (70~85) | 어깨 높이까지. |
| elbow_flexion_deg | — | 표준 15° (10~20) | 팔꿈치 각을 고정. |

**35 pec_deck — 펙덱 플라이 · 팔꿈치 높이**  
변수: arm_height — 팔꿈치가 어깨 높이를 넘는가

| 측정 항목 | A | B / 표준 | 의미 |
|---|---|---|---|
| shoulder_flexion_deg | 85° | 62° | 어깨 굴곡(0=팔 내림, 180=머리 위) |
| shoulder_horizontal_abduction_deg | 100° | 80° | 수평면 어깨 외전(가슴 앞 벌림) |
| elbow_flexion_deg | — | 표준 15° (10~25) | 팔꿈치 각 고정. |

## 6. 기구·그립

| id | 기구 | 핵심 치수 | 근거등급 |
|---|---|---|---|
| barbell_olympic | 올림픽 바벨 | mass_kg=20.0, total_len_mm=2200.0, shaft_dia_mm=28.0, sleeve_dia_mm=50.0 | measured |
| barbell_deadlift | 데드리프트 바 | mass_kg=20.0, total_len_mm=2400.0, shaft_dia_mm=27.0, sleeve_dia_mm=50.0 | measured |
| barbell_women | 여성용 바벨 | mass_kg=15.0, total_len_mm=2010.0, shaft_dia_mm=25.0, sleeve_dia_mm=50.0 | measured |
| plate_450 | 원판 450 mm(20/25 kg) | dia_mm=450.0, thick_mm_20kg=55.0, thick_mm_25kg=65.0 | measured |
| plate_325 | 원판 325 mm(10 kg) | dia_mm=325.0, thick_mm=32.0 | measured |
| dumbbell_standard | 덤벨(고정식) | handle_dia_mm=32.0, handle_len_mm=120.0, head_dia_mm=110.0 | estimated |
| kettlebell_16 | 케틀벨 16 kg | mass_kg=16.0, handle_dia_mm=33.0, bell_dia_mm=210.0 | estimated |
| cable_stack | 케이블 스택(선택식) | pulley_dia_mm=100.0, min_increment_kg=2.5, cable_dia_mm=6.0, handle_len_mm=200.0 | estimated |
| bench_flat | 플랫 벤치 | height_mm=450.0, pad_len_mm=1200.0, pad_width_mm=300.0, pad_thick_mm=70.0 | measured |
| bench_incline_30 | 인클라인 벤치 30° | height_mm=450.0, pad_len_mm=1200.0, pad_width_mm=300.0, incline_deg=30.0 | measured |
| bench_incline_45 | 인클라인 벤치 45° | height_mm=450.0, pad_len_mm=1200.0, pad_width_mm=300.0, incline_deg=45.0 | measured |
| pullup_bar | 풀업 바 | dia_mm=32.0, height_mm=2400.0, width_mm=1200.0 | measured |
| dip_bars | 평행봉 | bar_dia_mm=40.0, bar_gap_mm=500.0, height_mm=1000.0 | estimated |
| leg_press_45 | 45° 레그프레스 | sled_angle_deg=45.0, footplate_w_mm=800.0, footplate_h_mm=900.0 | estimated |
| leg_extension_machine | 레그 익스텐션 머신 | seat_back_deg=100.0, pivot_z_mm=480.0, shin_pad_len_mm=300.0 | estimated |
| leg_curl_machine | 레그 컬 머신(라잉) | pad_len_mm=900.0, pivot_z_mm=300.0 | estimated |
| lat_pulldown_machine | 랫풀다운 머신 | bar_len_mm=1200.0, thigh_pad_z_mm=600.0, seat_z_mm=450.0 | estimated |
| pec_deck | 펙덱 머신 | seat_z_mm=450.0, handle_start_deg=80.0, pad_width_mm=300.0 | estimated |
| seated_row_machine | 시티드 로우(케이블) | foot_plate_mm=300.0, seat_z_mm=450.0, pulley_z_mm=200.0 | estimated |

하중원(`equipment.load_source`) — plates: 바벨 원판(양쪽 대칭, 축 z 고정) · stack: 케이블·머신 스택(도르래 방향 장력) · dumbbell: 덤벨 2개(손 위치 추종) · kettlebell: 케틀벨 1개(손 위치 추종) · machine: 머신 슬레드/암(축 고정, 반력 경로) · bodyweight: 외부 하중 없음. CoM 계산은 이 값에 따라 외부 질량을 뼈 로컬 프레임에 붙인다(`env_biomechanics_matrix.conventions.load_attach_rule`).

**그립 규칙** — 견봉간 기준값 400 mm(성인 남 75 kg 모델). 너비는 배수로 적는다.

| style | 이름 | 엄지 | 메모 |
|---|---|---|---|
| none | 그립 없음 | — | 기구를 잡지 않는 동작(맨몸·머신 발/발목 패드). |
| overhand | 오버핸드(회내) | wrapped | 손등 위. 바는 손바닥 주름 아래에 놓인다. |
| underhand | 언더핸드(회외) | wrapped | 손바닥 위. 이두가 개입한다. |
| neutral | 뉴트럴(중립) | wrapped | 손바닥이 마주 봄. 손목 중립 부하가 가장 작다. |
| hook | 훅 그립 | over_index | 엄지를 검지 위로 감싼다. 데드리프트 한정, 그립 실패를 막는다. |
| thumbless | 썸리스 | none | 엄지를 감지 않는다. 바가 손에서 굴러 나갈 수 있어 formcheck 카드에서는 금지한다. |

썸리스 금지: `04_bench_press`, `05_overhead_press`, `03_deadlift_setup`, `23_sumo_deadlift`, `33_front_squat`, `01_squat_heels`, `02_squat_knees`

## 7. hl(하이라이트) 검증 결과

`char1` 메시는 버텍스 그룹 **93개**다. `render0X.py` 의 `set_hl()` 은 없는 이름을 경고만 찍고 넘기므로, 이름 하나가 틀리면 **에러 없이 점등만 사라진다**. 그래서 DB 의 모든 hl 이름을 스냅샷(`char1_vertex_groups.json`)과 대조한다.

| 계열 | 개수 | 예 |
|---|---|---|
| segment(뼈대 피부) | 24 | Head, Hips, LeftArm, LeftFoot, LeftForeArm, LeftHand |
| patch(근육·관절·접지) | 38 | BICEPS, CORE, DELT_ANT, DELT_LAT, DELT_POST, ERECTOR_SPINAE |
| finger | 30 | L_index_1, L_index_2, L_index_3 … |
| helper | 1 | JOINT_SMOOTH |

검증 결과: **DB 전 종목 hl 이름 100% 실존**(미존재 0개). 2026-12-03 상체 근육 15종이 실제 그룹으로 들어와 대흉근·광배·삼각근 3분할·이두·삼두·승모·중둔근 + 전완 굴곡근·능형근·전거근·회전근개를 **전용 마스크**로 칠한다(상체 근육 프록시 0종).

| 영역 | 품질 | 실제 그룹 | 설명 |
|---|---|---|---|
| achilles | good | Left_ACHILLES, Right_ACHILLES |  |
| adductors | good | Left_ADDUCTORS, Right_ADDUCTORS |  |
| biceps | good | BICEPS |  |
| calves | good | Left_CALF, Right_CALF |  |
| chest | good | PECS_STERNAL, PECS_CLAVICULAR | 대흉근 흉골부·쇄골부 전용 마스크(2026-12-03). 쇄골부는 상단 띠다. |
| core | good | CORE |  |
| delt_ant | good | DELT_ANT |  |
| delt_lat | good | DELT_LAT |  |
| delt_post | good | DELT_POST |  |
| deltoid | good | DELT_ANT, DELT_LAT, DELT_POST | 삼각근 전/중/후면 전용 마스크(2026-12-03). 부위별로 따로 칠할 수 있다. |
| erector_spinae | good | ERECTOR_SPINAE |  |
| forearm | good | LeftForeArm, RightForeArm |  |
| forearm_flex | good | FOREARM_FLEX | 전완 굴곡근(상완요골근·원회내근·손목굴곡근) 전용 마스크(2026-12-03 2차). |
| forefoot | good | Left_FOREFOOT, Right_FOREFOOT |  |
| glute_medius | good | GLUTE_MED |  |
| gluteus_maximus | good | GLUTES |  |
| hamstrings | good | Left_HAMSTRINGS, Right_HAMSTRINGS |  |
| hip_joint | good | Left_HIP, Right_HIP |  |
| knee_joint | good | Left_KNEE, Right_KNEE |  |
| lats | good | LATS |  |
| neck | proxy | neck | 목 피부. 상부 승모 일부만 덮는다. |
| patellar_tendon | good | Left_PATELLAR, Right_PATELLAR |  |
| quadriceps | good | Left_QUADS, Right_QUADS |  |
| rhomboids | good | RHOMBOIDS | 능형근 전용 마스크(2026-12-03 2차). 견갑대 안쪽 띠 — 승모와 배타 분할. |
| rotator_cuff | good | ROTATOR_CUFF | 회전근개(극하근·소원근 부위) 전용 마스크(2026-12-03 2차). 후면 삼각근 안쪽. |
| serratus | good | SERRATUS | 전거근 전용 마스크(2026-12-03 2차). 대흉근 아래 경계 ~ 늑골 옆면. |
| thorax_spine | proxy | Spine, Spine01, Spine02 | 척추 주변 피부. 광배·승모·능형의 실제 근육면과는 다르다. |
| traps_mid_low | good | TRAPS_MID_LOW |  |
| traps_upper | good | TRAPS_UPPER |  |
| triceps | good | TRICEPS |  |

### 상체 근육 그룹 — 미구현 0개

`FOREARM_FLEX`·`RHOMBOIDS`·`SERRATUS`·`ROTATOR_CUFF`까지 2차로 추가해, 카탈로그가 쓰는 상체 근육 이름이 전부 char1 에 존재한다.

등 한 판은 LATS·TRAPS_MID_LOW·RHOMBOIDS·ROTATOR_CUFF 로 **겹침 없이** 분할했고(경계 크로스페이드), 그 밖의 프록시(Spine01·LeftArm 등)는 아직 카드가 없는 14~35번 종목의 hl 이다. 카드를 만들 때 전용 마스크로 바꿔 쓴다.

→ 2026-12-03 반영: 위 15개는 `shared/tools/build_upper_muscles.py` 가 char1 에 이진 마스크(경계 페더)로 만들고, `hl_rules.region_proxy` 의 해당 항목을 `quality: good` 으로 바꿨다. 등 한 판(LATS·TRAPS_MID_LOW·RHOMBOIDS·ROTATOR_CUFF)은 **한 번만 나누는** 배타 분할이라 같이 점등해도 겹침 띠가 생기지 않는다(경계 크로스페이드 330정점).

### 발견한 과거 결함 (2026-12-03 수정 완료)

- `fc06/specs_06.json`(06 플랭크)의 hl 이 `RECTUS_ABDOMINIS` 를 지정해 **점등이 조용히 무시**됐다(복부가 안 빛난 카드). `solve_06.py` 를 `CORE` 로 고치고 재렌더했다. `test_existing_render_specs_use_real_groups` 의 예외 목록도 비웠다.

## 8. 근거 등급 — 확인된 것과 추정을 구분

| 등급 | 뜻 | 예 |
|---|---|---|
| measured | 논문·실측표 인용(표본·조건 명시) | 스모 스탠스 70±11 cm (Escamilla 2000), 벤치 30° (Rodríguez-Ridao 2020) |
| derived | 기하·정역학 식으로 닫힌 계산 | 몸통 5°+대퇴 30° → 고관절 굴곡 92° (케이틀벨 스윙 하단) |
| consensus | NSCA/ACE/NASM/ExRx 지침 | 스쿼트 몸통 30°, 플랭크 180° 일직선 |
| inherited | 기존 01~14 표에서 승계(근거는 legacy why) | 01~14 의 각도표 57항목 |
| estimated | 문헌 근거 약함 / 모델에서 정한 값 — **QC hard limit 금지** | 견갑 거상 mm, 기구 치수 일부, 머신 패드 각 |

`estimated` 항목 **39개**: 15 shoulder_elevation_mm, 16 torso_incline_deg, 16 elbow_flexion_top_deg, 16 shoulder_abduction_deg, 17 torso_incline_deg, 17 hip_flexion_deg, 17 knee_flexion_deg, 17 elbow_flexion_top_deg, 18 elbow_flexion_bottom_deg, 19 upper_arm_abduction_deg, 19 elbow_flexion_bottom_deg, 19 shoulder_elevation_mm, 20 elbow_flexion_deg, 20 shoulder_horizontal_abduction_deg, 20 shoulder_flexion_deg, 22 shoulder_flexion_deg, 22 elbow_flexion_deg, 22 shoulder_external_rotation_deg, 24 front_shin_incline_deg, 25 knee_flexion_bottom_deg, 25 ankle_dorsiflexion_deg, 26 knee_flexion_deg, 26 hip_flexion_deg, 26 trunk_sway_deg, 27 knee_flexion_top_deg, 27 hip_flexion_deg, 29 shoulder_flexion_deg, 29 elbow_flexion_deg, 29 elbow_flexion_bottom_deg, 30 upper_arm_abduction_deg, 31 pelvic_tilt_deg, 31 shoulder_flexion_deg, 32 knee_flexion_deg, 32 torso_incline_deg, 32 shoulder_flexion_deg, 33 torso_incline_deg, 34 shoulder_abduction_deg, 35 shoulder_flexion_deg, 35 shoulder_horizontal_abduction_deg

이 목록은 '지금 카드에 숫자로 쓰면 안 되는 것' 목록이기도 하다. measured/consensus 로 올리려면 그 항목만 실측하면 된다(예: manifest 에서 견갑 거상 mm 를 재서 근거로 붙인다).

## 9. 알려진 불일치 · 다음 작업

1. ~~`com_validator.SUPPORT_MODES` 에 `hang` 이 없다.~~ 2026-12-03 **추가 완료** — 지지면 = 양손 접점(`groups=['hands']`). 14·15(풀업·친업)가 이 모드를 쓸 수 있다. 기존 호출부의 `groups={'hands': …}` 폴백도 그대로 동작한다.
2. **`equipment.py` 에 바벨·벤치·풀업바·랙만 있다.** 케이블·덤벨·케틀벨·머신(레그프레스/익스텐션/컬/펙덱/랫풀다운)은 카탈로그에 `estimated` 로 넣었다(제조사 표준 미확인). 실측 캘리브레이션이 필요하면 지금 수치를 기준값으로 쓰면 된다.
3. ~~상체 근육 그룹 4개 부재~~ 2026-12-03 **추가 완료** — `FOREARM_FLEX`·`RHOMBOIDS`·`SERRATUS`·`ROTATOR_CUFF` 를 같은 방식(본 국소 좌표계 + 메시 페더)으로 넣었다. 남은 프록시는 카드가 아직 없는 14~35번 종목의 hl 이다.
4. **`specs_XX.json` 과 DB 의 이중 관리.** 지금 렌더는 여전히 fc 폴더 스펙을 읽는다. fc08 부터는 `PC.pose_spec()` 로 스펙을 만들어 쓰면 DB 가 단일 원본이 된다(수치 불일치 재발 방지).
5. **A vs B '측정 증거' 형식 통일.** legacy 는 `measured_proof` 가 문장, 신규는 리스트다. 카드에 실을 수치는 `variant_table()` 로 뽑으므로 실무 영향은 없지만, 문서화는 리스트로 통일하는 편이 낫다.

### fc08 이후 추천 순서 (패턴 다양성 × 숏폼 수요 기준)

| 순서 | 종목 | 이유 |
|---|---|---|
| 1 | 15 chin_up | 14(풀업) 자산·카메라 재사용, 상단 범위 대비가 가장 직관적 |
| 2 | 21 lateral_raise | 정면 카드 1장으로 끝. Coratella 2020 로 '엄지 아래' 오류를 정량 반박 |
| 3 | 16 lat_pulldown | 머신·케이블 첫 진입. seated 지지모드 검증 |
| 4 | 23 sumo_deadlift | 03 자산 재사용 + 스탠스 폭 하나로 승부 |
| 5 | 24 bulgarian_split_squat | lunge_split 두 번째. 스텝·벤치 높이 표준이 이미 있음 |
| 6 | 32 kettlebell_swing | 힙 힌지 vs 스쿼트 대비, McGill 실측 근거 |
| 7 | 25 leg_press | 골반 말림 = 측면 카드 1장 |
| 8 | 30 overhead_triceps_ext | Maeo 2022 로 '오버헤드가 낫다'를 카드화 |
| 9 | 31 hanging_leg_raise | 14·15 와 같은 봉 자산 재사용 |
| 10 | 19 chest_dip | 평행봉 신규 기구 1개만 추가하면 됨 |

## 10. 재생성·검증 절차

```bash
# 1) 버텍스 그룹 스냅샷 (Blender 필요, blend 가 바뀌었을 때만)
LD_LIBRARY_PATH=/workspace/tools/lib/usr/lib/x86_64-linux-gnu \
  /workspace/tools/blender-4.5.17-linux-x64/blender -b -noaudio --factory-startup \
  --python work/avsb/shared/tools/dump_vertex_groups.py
# 2) DB 재생성 → 3) 문서 재생성 → 4) 검증
python3 work/avsb/shared/tools/build_catalog.py
python3 work/avsb/shared/tools/build_master_md.py
python3 work/avsb/shared/pose_catalog.py --check && python3 -m pytest work/avsb/shared/tests -q
```

검증이 잡는 것(테스트 음성 대조군으로 증명): 없는 버텍스 그룹, 범위 밖 model, 선언 안 한 A/B 차이, legacy 수치 변조, 측정어휘 오타, 금지된 썸리스, 출처 URL 누락.

## 11. 변경 이력

- **v1.0 (2026-12-02)** — 01~14 승계 + 15~35 신규 저작. 9패턴·35쌍·출처 83. char1 버텍스 그룹 스냅샷(78) · hl 검증 · `pose_catalog` 로더/검증기 · pytest 24 · 이 문서.

