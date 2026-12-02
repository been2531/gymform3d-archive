# formcheck.ink 01 v3 · 02 squat_knees — 손바닥 방향·발광 셰이더 수정 + 신규 카드

## 산출물
- `downloads/formcheck_rig_glow_test_v3.png` — 발광 셰이더 수정 후 테스트(수정 전 = `downloads/formcheck_rig_glow_test_before.png`)
- `downloads/formcheck_01_squat_heels_v3.png` (4400×2600 검수 시트)
- `downloads/formcheck_01_squat_heels_v3_card.png` (1080×1920 카드)
- `downloads/formcheck_02_squat_knees.png` (4400×2600 검수 시트)
- `downloads/formcheck_02_squat_knees_card.png` (1080×1920 카드)

## 1) 공용 리그 (`work/avsb/shared/formcheck_rig.blend`) rev.3

### 손바닥 방향 — 전완 회내로 수정
- 원인: 모델 rest 가 해부학 위치(손바닥 앞)라, 팔을 앞으로 뻗으면 손바닥이 하늘을 향했다.
- 수정: `pose_bl.angles_to_D` 에 **`fore_roll`**(전완 회내, 도) 추가 — 전완·손 본을 각자의 축 둘레로 돌린다.
  `roll_split`(0.45)로 손목이 받는 몫을 나눠 피부 뒤틀림을 분산.
- 스쿼트 스펙: `fore_roll = 150` → 좌/우 손바닥 법선 **(-0.08, 0.30, −0.95) / (0.08, 0.30, −0.95)** = 둘 다 바닥을 향한다(대칭 검증).
- 손가락: `hand_deform` 변형장을 **쓰지 않는다**. 회내 후 확대 검수에서 변형장이 손가락을 판처럼 뭉개고
  엄지를 뾰족하게 튀어나오게 만들었다(프리셋·fan 조합 3종 비교 촬영). 모델 rest 손이 가장 자연스럽다.

### 근육 발광 셰이더 — 근육 결 보존
- 이전: Emission Strength 6 을 Principled 위에 더해 붉은/초록 영역이 파스텔 살색·민트로 날아갔다.
- 수정: Base Color 를 **딥 톤으로 곱하기 물들임**(오류 `(0.22,0.008,0.004)` / 정답 `(0.012,0.17,0.042)`)
  + Emission 은 **AO 감쇠** (0.55·AO+0.45) × Strength 0.25 로 낮춰 근육 홈은 어둡고 볼록한 곳만 빛난다.
- hl 컬러 속성 경계는 이웃 평균 4회로 페더(톱니 완화).
- 마스크 15종: `{s}_QUADS` `{s}_HAMSTRINGS` `{s}_CALF` `{s}_KNEE` `{s}_HIP` `{s}_ADDUCTORS` `GLUTES` `ERECTOR_SPINAE` `CORE`.
  (rev.2 까지 오른쪽 대퇴 앞/뒤 판정이 뒤집혀 있던 버그 수정 — QUADS_L 5670 / QUADS_R 5621 대칭 확인)

## 2) 01번 v3 — 재렌더
- v2 와 같은 자세 스펙(hip85 knee112/107 ankle34/0 torso30/44 …)에 fore_roll 만 추가.
- 실측 유지: A 뒤꿈치 **52.0 mm**(볼 7.8) / B **2.8 mm**(볼 2.3).
- 시트 구성: 좌 1080×1920 카드 미리보기 + 우 A/B 별 ① 손 확대 ② 발목·발바닥 접지(FLOOR 0·52mm) ③ 전신 측면 ④ 전신 정면 + 실측.

## 3) 02번 squat_knees — 신규
- **A(오답)** valgus 10° · 대퇴 내회전 8° · 발목 회내 8° → 무릎 간격 **73 mm**, 무릎이 2번째 발가락 선보다 **66 mm 안쪽**, 안쪽 아치 5 mm 들뜸.
- **B(정답)** valgus −2.6° → 무릎 간격 **244 mm**, 무릎–2번째 발가락 선 **+6 mm**, 발바닥 전체 접지 2.8 mm.
- valgus 구현: 대퇴 방향과 안쪽(-X)의 외적 축으로 대퇴를 회전하고, 정강이는 반대로 돌려 **발목 x 를 제자리**에 둔다(발 접지 유지, 수치 검증).
- 카드 메인 뷰 = 정면 오쏘(yaw 90°). 우측 검수 ① 무릎·정면 확대 ② 손·전완 확대 ③ 발·정렬 확대(무릎 수직선·2번째 발가락 점선·오프셋 화살표) ④ 전신 정면 ⑤ 전신 측면.
- 2번째 발가락 선 = 발가락 줄의 안쪽 끝에서 폭의 30 % 지점(모델 발가락이 융합 메시라 개별 발가락 분리 불가 → 기하 규칙으로 정의).

## 렌더 파이프라인
- `render3.py` — 공용 .blend 를 열어 hl 지정 → 포즈 → 접지 → 태그별 카메라(front/side/foot/align/knee/hand) → `_manifest3.jsonl` 에 실측·카메라 기록.
- `build_shared_rig2.py` — 공용 리그 재빌드(손 변형 없음·새 셰이더·마스크 15종·문서 블록).
- `compose3.py` — 두 시트/카드 합성(Noto Sans KR).
- `specs_v3.json` — 01A/01B/02A/02B/GLOW 포즈 스펙.

## 남은 것·주의
- `hand_deform.py` 는 프리셋을 남겨두되 기본 미적용(주먹·바 그립용). 손가락을 실제로 굽혀야 하는 카드(바벨 그립 등)에서 다시 검증 필요.
- 3D 저장소 푸시/PR 없음(브리프 지시). 로컬 산출물만.
