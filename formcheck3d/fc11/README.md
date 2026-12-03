# fc11 — 푸시업 · 허리 처짐 (HIP SAG / STRAIGHT LINE)

`@formcheck.ink` 3D A vs B 카드 11편.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_11_pushup.png` (`_sheet.png` 동일, 4400×2600) |
| 카드 | `/workspace/downloads/formcheck_11_pushup_card.png` (1080×1920) |

## 솔버 — `PushupGeometry` (공용)

플랭크(`balance.ProneGeometry`)는 **아래팔** 접지지만 푸시업은 **손바닥** 접지다.
`shared/balance.py` 의 `PushupGeometry(ProneGeometry)` 가 접지점만 바꾼다.

- root pitch 를 이분법으로 풀어 **손바닥과 발볼/발가락**을 동시에 바닥에 앉힌다.
- 지지면 = 손 2점 + 발 2점 볼록껍질, CoM 여유를 함께 낸다.

### v2 (2026-12-03) — 손·발목·발끝 근본 수정

사용자 반려: *"누가봐도 손이랑 발목이랑 발이랑 다 이상한데?"*

| 결함(v1) | 원인 | 수정 |
|---|---|---|
| 손가락이 바닥을 **143 mm** 뚫음 | 손(Hand) 축이 `flex+elbow+wrist` 한 평면 각으로만 정해져 손이 52° 아래로 꽂혔다. 손바닥 법선을 아래로 맞추는 트위스트가 손 축과 수직이 아니라 메시가 뭉개졌다 | `wrist = 90 + root_pitch − flex − elbow` (손 축 = **월드 수평**) → 손목 폄 52°, 손바닥·손가락이 플랭크와 같이 눕는다 |
| 손바닥이 16 mm 파묻힘 | 접지 기준을 손목 −30 mm 로 잡았다 | 손목 −**46 mm** (메시 실측: 06 플랭크 손목 45 mm 에서 손바닥 −0.9 mm) |
| 발끝이 바닥을 **53 mm** 뚫고 발등이 꺾임 | 발가락이 발(Foot)에 강체로 묶여(`toe_follow`) 발 pitch 20° 를 그대로 따라 내려갔다 | `toe = −root_pitch` + `toe_flat`(toe_follow 해제) → 발가락이 **월드 수평**(발볼로 딛고 뒤꿈치가 선다). 접지 기준 ToeBase 관절 **37.6 mm** |
| 오른손 너클 36° · 새끼 29 mm 관통 | `hand_roll` 회전축이 변마다 좌우 반전이라 같은 +14° 가 두 손을 반대로 기울였다 | `pose_v4` 에 변별 `hand_roll_L/R` 추가(푸시업은 우 −14). 기존 스펙은 공통값 그대로라 불변 |
| QC 가 PASS 인데 메시는 FAIL | `compose11` 이 솔버 QC(`specs_11.json`)를 찍었다 | 렌더 매니페스트(메시 실측)의 QC 를 찍고, 플랭크 전용 항목 대신 `qc.pushup_checks` 를 태운다 |

```bash
python3 fc11/solve_11.py      # specs_11.json + _qc11.json (Blender 불필요)
blender -b --factory-startup -noaudio -P fc11/render11.py -- fc11/specs_11.json 11B side fc11/shots/11B_side.png 32 11B
blender ... 11B hand fc11/shots/11B_hand.png 40     # 1:1 손 (손목·손바닥·손가락)
blender ... 11B foot fc11/shots/11B_foot.png 40     # 1:1 발 (발목·발볼·발가락)
python3 fc11/compose11.py
```

## 실측 (2026-12-03, 렌더 메시)

| | A HIP SAG | B STRAIGHT LINE |
|---|---|---|
| 몸통선(어깨–골반–발끝) | 166.7° | 181.1° |
| 골반 높이 | 168 mm | 243 mm |
| 팔꿈치 굴곡 | 93.2° | 93.2° |
| 손목 폄 | 42.7° | 52.2° |
| 손바닥 · 손가락 접지 | +1.1 · +2.2 mm | +0.8 · +1.9 mm |
| 손허리 수평 | 8.4° | 8.4° |
| 발가락 · 발볼 접지 | −0.5 · −0.5 mm | +0.6 · +2.1 mm |
| 뒤꿈치 들림 · 발 기울기 | 45 mm · 61° | 61 mm · 70° |
| QC (`qc.pushup_checks`, 16항목) | PASS | PASS |

카탈로그: B 175~185°, A 160~170°(골반 처짐), 팔꿈치 85~95°.
`FC_RES_SIDE=960x560` — 이 환경은 data limit 2 GB 라 1240×720 에서 OIDN 이 OOM 난다.
