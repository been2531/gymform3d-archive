# fc11 — 푸시업 · 허리 처짐 (HIP SAG / STRAIGHT LINE)

`@formcheck.ink` 3D A vs B 카드 11편.

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_11_pushup.png` (4400×2600) |
| 카드 | `/workspace/downloads/formcheck_11_pushup_card.png` (1080×1920) |

## 솔버 — `PushupGeometry` (공용)

플랭크(`balance.ProneGeometry`)는 **아래팔** 접지지만 푸시업은 **손바닥** 접지다.
`shared/balance.py` 의 `PushupGeometry(ProneGeometry)` 가 접지점만 바꾼다.

- root pitch 를 이분법으로 풀어 **손바닥(손목−30 mm)과 발끝**을 동시에 바닥에 앉힌다.
- 지지면 = 손 2점 + 발 2점 볼록껍질, CoM 여유를 함께 낸다.

```bash
python3 fc11/solve_11.py      # specs_11.json + _qc11.json (Blender 불필요)
blender ... -P fc11/render11.py -- fc11/specs_11.json 11B side fc11/shots/11B_side.png 40 11B
python3 fc11/compose11.py
```

## 실측 (2026-12-03)

| | A HIP SAG | B STRAIGHT LINE |
|---|---|---|
| 몸통선(어깨–골반–발끝) | 166.7° | 181.1° |
| 골반 높이 | 152 mm | 227 mm |
| 팔꿈치 굴곡 | 93.2° | 93.2° |
| 손바닥 접지 | ±3 mm | ±3 mm |
| QC | PASS | PASS |

카탈로그: B 175~185°, A 160~170°(골반 처짐), 팔꿈치 85~95°.
