# pad_contact — 평면(패드·매트)에 닿는 **연부 압축** (2026-12-02)

04번 벤치에서 둔근이 패드 위로 21.1 mm 떴다. 원인은 조형(승인된 후방돌출 12.79 cm)이라
조형을 되돌리면 실루엣이 깨지고, 골반을 돌려 앉히면 상배부가 뜬다(회전으로는 두 접점 동시 불가).
실제 살은 체중에 눌려 퍼진다 — 그 성분만 만드는 모듈이다.

## 규칙

가장 낮은 점(d_min) 기준으로

    접촉면  d ≤ d_min + patch_mm :  Δ = d − settle      (눌려 평평해진 면)
    완충    d < d_min + band_mm  :  Δ = (d_p − settle)·(1 − smooth(t))
    밖                            :  0

+ 눌린 부피만큼 접촉 중심에서 바깥으로 `spread·Δ` 만큼 민다(부피 보존 근사).
+ 변위장을 메시 그래프에서 **라플라시안 평탄화**(6회) 한 뒤 가장 깊은 변위를 다시 맞춘다
  — 평탄화 없이는 접촉면 가장자리에 삼각형이 늘어나 '주름/스파이크'가 생긴다.

기본값 `band 60 · patch 22 · settle 1.0 · spread 0.35 · smooth 6`.

## 쓰는 곳

| 경로 | 내용 |
|---|---|
| `shared/pad_contact.py` | numpy 변형(`displace`)·그래프 평탄화(`smooth_on_graph`)·Blender 베이크(`apply`) |
| `shared/pad_cloud_glute.json` | rest 둔근 표면 점 구름(3,841 정점, Hips 회전 기준) — 솔버 예측용 |
| `fc04/build_pad_cloud.py` | 위 JSON 생성(리그에서 추출) |
| `fc04/probe_glute_offset.py` | 접점 상수 실측(둔근 depth 120.5 mm) |
| `fc04/eval04.py::soft_contact` | 골격 접점 + 눌린 접지 예측(순수 numpy) |
| `fc04/render04.py` | 포즈 적용 뒤 GLUTES 를 패드에 눌러 **베이크**하고 렌더·실측 |
| `shared/tests/test_pad_contact.py` | 규칙 5건(평탄화·band 격리·순서 보존·평탄화 품질·퍼짐) |

## 04 결과

04B: 골격 +20.7 → 접촉면 **+1.4 mm**, 눌린 살 19.7 mm, 접촉면 64×47 mm, 5점 5/5, QC PASS.
04A: 76.0 mm 그대로(band 밖 — 들린 엉덩이를 건드리지 않는다).
