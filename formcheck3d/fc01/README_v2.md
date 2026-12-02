# 01번 squat_heels v2 — 손 리깅 + 전신 재검수

## 산출물
- `downloads/formcheck_01_squat_heels_v2.png` (4400×2600) 검수 시트
- `downloads/formcheck_01_squat_heels_v2_card.png` (1080×1920) 카드 단독
- `downloads/formcheck_rig_glow_test.png` 공용 리그 발광 테스트

## 손 리깅 (hand_deform.py)
- `human-muscles` GLB 는 손 정점이 `LeftHand/RightHand` 한 본에만 묶여 있어 손가락이 뻣뻣했다.
- 손가락 축(F: 손목→손끝)과 손바닥 법선(N)을 실측하고, 정점마다 **MCP·PIP·DIP 관절 체인**을
  2D(s,h) 평면에서 굽히는 **연속 변형장**을 적용. 관절 위치는 손가락별 길이(17.2~20.4cm)로 보정.
- 부챗살(fan) 수렴 회전으로 벌어진 손가락을 중지 쪽으로 모은다.
- 프리셋: relaxed_open / soft_curl / squat_relaxed / light_fist / bar_grip / soft_not / fist_not / squat2 / squat3

## 자세 (sq_spec2.json)
- B: hip85 knee107 ankle0 torso44 head-22 arm38 elbow20 out-12
- A: hip85 knee112 ankle34 torso30 head-16 arm38 elbow20 out-12
- 발 접지: A 뒤꿈치 52.0mm(볼 7.8) / B 2.8mm(볼 2.3) — 기존 통과 기준 유지(_ground2.jsonl)

## 공용 리그
- `work/avsb/shared/formcheck_rig.blend` — 근육 마스크 13종, HL_ERROR/HL_TARGET 'hl' 컬러 속성 셰이더,
  손 프리셋·02~06 포즈 스펙 템플릿을 Text 블록으로 포함.
