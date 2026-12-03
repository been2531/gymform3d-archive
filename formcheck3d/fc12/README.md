# fc12 — 힙 쓰러스트 · 갈비 벌어짐 (RIBS FLARED / RIBS DOWN)

| 산출물 | 경로 |
|---|---|
| 검수 시트 | `/workspace/downloads/formcheck_12_hip_thrust.png` (4400×2600) |
| 카드 | `/workspace/downloads/formcheck_12_hip_thrust_card.png` (1080×1920) |

## 렌더 — `render12.py`

앙와위(root pitch −90)로 눕히고 **상배부가 벤치 패드에, 발바닥이 바닥에** 오도록 배치한다.
바는 골반 위(`equipment.Barbell`)에 얹고, 패드 상면은 몸(상배부) 실측 높이에 맞춘다.

- `hip`/`shin` 으로 thigh 각·정강이 수직을 잡는다(정강이 수직 = 상단 표준).
- A/B 는 **상단의 흉추 신전**만 바꾼다 — A −12°, B 0°. 리그에 늑골 자유도가 없어
  갈비 벌어짐을 흉추 신전으로 모델링한다(시트에 명시).

```bash
blender ... -P fc12/render12.py -- fc12/specs_12.json 12B side fc12/shots/12B_side.png 40 12B
python3 fc12/compose12.py
```

## v2 (2026-12-03) — 발바닥을 평평하게

v1 은 `specs_12.json` 에 `ankle: 0.0` 이 박혀 있어, 몸이 −90° 눕은 상태에서 발이 **발뒤꿈치로만**
서고 발끝이 100 mm 떠 있었다(발 pitch 49.6°). 앙와위에서 발바닥이 바닥과 평행이 되는 값은
`ankle = 90`(= −root_pitch, `SupineGeometry.place` 의 기본값과 같은 뜻) — 메시 발바닥 z 범위 8.3 mm.
이제 **발바닥 전체가 바닥에 닿는** 표준 힙 쓰러스트 하단이 된다(리그 좌우 다리 길이차로 오른발 5 mm 잔차).

## 실측 (2026-12-03, 렌더 메시)

| | A RIBS FLARED | B RIBS DOWN |
|---|---|---|
| 몸통 기울기 | −12.5° | −1.6° |
| 골반 높이 | 572 mm | 589 mm |
| 바 축 높이 | 622 mm | 622 mm |
| 발바닥(좌/우) | 0 / 5 mm | 0 / 5 mm |
| 패드 상면 | 400 mm | 448 mm |

카탈로그: 상단 몸통 85~95°(바닥 평행) · 정강이 수직 · 요추 신전 −14~−10°(A) / 0~2°(B).
