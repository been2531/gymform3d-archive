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

## 실측 (2026-12-03)

| | A RIBS FLARED | B RIBS DOWN |
|---|---|---|
| 몸통 기울기 | −12.5° | −1.6° |
| 골반 높이 | 545 mm | 563 mm |
| 바 축 높이 | 596 mm | 596 mm |
| 발바닥 | 0 / 12 mm | 0 / 12 mm |
| 패드 상면 | 422 mm | 422 mm |

카탈로그: 상단 몸통 85~95°(바닥 평행) · 정강이 수직 · 요추 신전 −14~−10°(A) / 0~2°(B).
