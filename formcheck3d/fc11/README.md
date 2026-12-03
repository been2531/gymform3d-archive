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
| 손가락이 바닥을 **143 mm** 뚫음 | 손(Hand) 축이 `flex+elbow+wrist` 한 평면 각으로만 정해져 손이 52° 아래로 꽂혔다 | `wrist = 90 + root_pitch − flex − elbow` (손 축 = 월드 수평) |
| 손바닥이 16 mm 파묻힘 | 접지 기준을 손목 −30 mm 로 잡았다 | 손목 −**46 mm** (메시 실측) |
| 발끝이 바닥을 **53 mm** 뚫고 발등이 꺾임 | 발가락이 발(Foot)에 강체로 묶여(`toe_follow`) | `toe = −root_pitch` + `toe_flat` |

### v3 (2026-12-03) — 팔·발의 **3D 배치** (2차 반려 *"넌 안이상해?"*)

v2 는 수치 QC 16/16 이었지만 사람 눈에는 여전히 어색했다. 원인은 **평면 사슬**이었다.

| 결함(v2) | 원인 | 수정 |
|---|---|---|
| **손이 얼굴 아래(어깨보다 80 mm 앞)** | `pose_v4` 의 팔은 위팔·전완이 한 사슬(`arm_flex+elbow+wrist`)이라, 어깨 외전을 주면 위팔·전완이 **똑같이** 벌어져 손이 몸 밖·앞으로 밀린다. 옆에서 보면 팔이 '천막' | `pose_v4` 에 `ua_dir`·`fa_dir`·`hand_dir`(몸통 좌표 단위벡터) 추가 → 위팔 외전 34°·수평 12° 아래, 전완은 수직 22° 앞. **손이 어깨 아래·0.14 m 뒤**(해부 하단), 팔꿈치는 몸통 뒤·옆 45° |
| **발목이 띠처럼 찌그러짐** | `ankle=-45` 는 발끝을 **머리 쪽으로** 돌려 발목을 54° **배굴곡**했다(발목 내각 76° — 해부 불가). 발이 다리 밑으로 접혀 '주먹'처럼 보였다 | 발끝을 **몸 바깥**으로(`ankle=+20`) → 발목 내각 146°(플랜트플렉스), 발 기울기 39°, 발목 0.13 m·뒤꿈치 84 mm 들림 |
| 손가락 '게' 모양 | 손가락 끝을 바닥에 붙이려 `finger_scale` 을 2.0/1.65/1.5/1.45 로 올려 과하게 말았다 | 플랭크 수준(1.8/1.45/1.3/1.25) — 손끝 4.8 mm, 손바닥 −0.1 mm |
| 몸이 **떠 보임**(어깨 0.397 m) | 평면 사슬 + 90° 팔꿈치는 어깨를 0.45 m 로 밀어올린다 | 3D 사슬로 어깨 **0.308 m**(실사 하단과 같은 높이) |
| QC 가 PASS 인데 메시는 FAIL | `compose11` 이 솔버 QC(`specs_11.json`)를 찍었다 | 렌더 매니페스트(메시 실측)의 QC 를 찍고 `qc.pushup_checks` 를 태운다 |

**실사 대조(근거)** — E3 Rehab "PERFECT PUSH-UPS" CORRECT 프레임(2026-06):
어깨 ~0.29–0.31 m · 손목이 어깨보다 0.13 m 뒤 · 전완 수직(팔꿈치가 손목 위) · 발끝으로 딛고 뒤꿈치가 선다.
NASM "chest nearly touches the floor", 팔꿈치는 몸통 45°. 카탈로그의 `elbow_flexion_bottom 90°` 는
**하프 렙**(어깨 0.45 m)이라 그대로 쓰면 몸이 떠 보인다 → `qc.PUSHUP_LIMITS["elbow_flex"]` 를
**98~130°**(내각 50~82°)로 다시 잡았다. 발 기울기 밴드도 58~88°(찌그러진 발) → **25~58°** 로 고쳤다.


### v4 (2026-12-03) — 엄지 · 발등 (사용자 3차 지적)

*"머지했는대, 팔굽혀펴기 자세에서 엄지손가락이 위로 쳐들려있는거나 발이 이상하게 굽혀있는 것 같아"*

| 결함(v3) | 원인 | 수정 |
|---|---|---|
| 엄지가 매트 위 **30~40 mm** 떠서 쳐들림 | `floor_flat` 프리셋의 엄지(t_cmc −20·t_mcp −14·t_ip −10)가 이 리그에서 엄지를 **위로** 접었다. 손목 관절이 44 mm 라 엄지 CMC 가 이미 43 mm 에서 시작한다 | 손 프리셋 `floor_flat_push`(–6/–9/–4 · tabd 10) — 엄지 관절 43 → 27 → 18 → 13 mm 로 내려앉아 엄지 살이 매트에 닿고 검지와 벌어진다(메시 실측 −3.8 mm 접지) |
| 발이 **주먹**처럼 굽어 보임 | `ankle 20` 에서 발 기울기 39°, 발가락 sole 을 바닥에 통째로 접어(toe = −pitch) 발가락이 발 밑으로 완전히 들어갔다 | 발등을 세우고(`ankle 8`, 발 기울기 **49°**) 발가락을 살짝 내려 **발끝 살**로 딛는다(`toe_ext 30`, 접지 기준 `toe_h_m 0.0737`). 뒤꿈치 여유 129 mm — Seedman "tall as possible on your toes / tips and base of the toes" |

메시 실측(v4): 엄지 −3.8 mm · 손가락 5~9 mm · 발끝 −0.2 mm · 발 기울기 49.1° · 뒤꿈치 129 mm · QC PASS(16항목).

```bash
python3 fc11/solve_11.py      # specs_11.json + _qc11.json (Blender 불필요)
blender -b --factory-startup -noaudio -P fc11/render11.py -- fc11/specs_11.json 11B side fc11/shots/11B_side.png 28 11B
blender ... 11B hand fc11/shots/11B_hand.png 20     # 1:1 손 (손목·손바닥·손가락)
blender ... 11B foot fc11/shots/11B_foot.png 22     # 1:1 발 (발목·발볼·발가락)
python3 fc11/compose11.py
```

> `toe_ext`·`toe_h_m` 은 `balance.PushupGeometry` 가 받는다(기본 0/0.0469 — 기존 스펙 불변).

## 실측 (2026-12-03 v3, 렌더 메시)

| | A HIP SAG | B STRAIGHT LINE |
|---|---|---|
| 몸통선(어깨–골반–발끝) | 169.7° | 181.0° |
| 골반 높이 | 138 mm | 204 mm |
| 어깨 높이 | 308 mm | 308 mm |
| 팔꿈치 굽힘 · 손목 폄 | 111.9° · 68° | 111.9° · 68° |
| 손목–어깨 앞뒤 | −0.14 m(어깨 아래·뒤) | −0.14 m |
| 손바닥 · 손가락 접지 | −0.3 · 4.6 mm | −0.1 · 4.8 mm |
| 손허리 수평 · 손 간격 | 8.4° · 452 mm | 8.4° · 452 mm |
| 발가락 · 발볼 접지 | +0.8 · +0.8 mm | −0.2 · −0.2 mm |
| 뒤꿈치 들림 · 발 기울기 | 97 mm · 46.2° | 84 mm · 39.0° |
| QC (`qc.pushup_checks`, 16항목) | PASS | PASS |

카탈로그: B 175~185°, A 160~170°(골반 처짐).
`FC_RES_SIDE=960x560` — 이 환경은 data limit 2 GB 라 1240×720 에서 OIDN 이 OOM 난다.
`three` 태그(940×860)도 OIDN OOM → `DENOISE=0` 으로 확인용만 뽑는다.
