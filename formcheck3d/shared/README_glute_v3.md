# 둔근 v3 — 단일 연속 외피 + 시상면 굴곡 드라이버 (2026-12-02)

사용자 승인("ㅇㅇ") 3대 개선점을 공용 모듈로 마무리한 작업본. v2 위에 얹었다.

| | v2 | **v3** |
|---|---|---|
| 둔근 연결 요소(섬) | 27 | **1** |
| 열린 경계 에지 | 1,016 | **166** (남은 것은 외곽 둘레) |
| 판 단차 p99 / 최대 | 2.17 / 2.49 mm | **1.83 / 2.10 mm** |
| 반경 거칠기 p90 | 1.55 mm | **1.14 mm** |
| 굴곡 드라이버 | `UpLeg` ROT_W 하나 | **4성분 시상면 pitch** |
| 선 자세 후방돌출 | 12.83 cm | 12.79 cm |
| 03B 후방돌출 / 면적비 | 16.82 / 0.888 | 16.81 / 0.889 |

## 1. `glute_skin.py` — 하나의 외피로 (정점 이동 + 용접)

1. `project_envelope()` — 고관절 중심 **구면 격자**(방위 1°·고도 1°, σ 1.2°)에 반경장을 모아
   매끈한 외피로 **방사 투영**(±4.5 mm, 정점 평균 0.6 mm). 섬별 오프셋이 아니라 모든 섬이
   같은 곡면 위에 놓이므로 판 단차가 사라진다.
2. `weld_seams()` — 서로 다른 섬의 경계 정점을 `snap 1.8 mm` 로 모은 뒤 그 정점만
   `remove_doubles 0.55 mm` 로 **용접**. 24조각 → 1개 연결 외피, 정점 4,321 → 3,841.
3. `report()` — 섬·열린 경계·경계 고리·판 단차·반경 거칠기를 수치로 남긴다(검수용).

보존: UV 1개·재질 clay 그대로, **둔근 밖 164,328 정점 이동 0 (0.0000 cm)**,
골격 56본 heads 불변, 웨이트 합 보존.

## 2. `glute_squash.py` — 시상면 굴곡(sagittal pitch) 드라이버

    로컬 Y축(대퇴) dy = 1 − 2(qx² + qz²),  dz = 2(qy·qz + qw·qx)
    pitch = −atan2(dz, dy)          # 굴곡 양수, 신전 음수
    f = clamp((pitch − 60) / (134 − 60), 0, 1)

- v2 의 `θ = 2·acos(ROT_W)` 는 회전축이 섞이면(외전·회전) 과대평가하고 부호가 없다.
- v3 는 **시상면 성분만** 보므로 02번(무릎 벌림 12°)·런지(한쪽 100°+외전 20°)에서도 정확하다
  (런지: v2 θw 101.5° → v3 pitch 97.8°, 과압착 3.7° 제거).
- 굴곡 0 에서 항등 → 01~14 의 선 자세·다른 각도 픽셀 동일.

실측(scale.y): 선 자세 1.000 · 01B 0.765 · 02A 0.759 · **03B 0.720** · 04A/B 1.000 ·
런지(왼다리) 0.844.

## 3. 파일

| 경로 | 내용 |
|---|---|
| `shared/formcheck_rig_glute_v3.blend` | 작업본 |
| `shared/formcheck_rig.blend` | **공용 원본 반영 완료**(백업 `formcheck_rig_base_2026-12-02_before_v3.blend`) |
| `shared/formcheck_rig_v5.blend` | 동일 사본(01·02 렌더 기본값) — v3 로 갱신 |
| `shared/glute_skin.py` · `glute_squash.py` | 모듈(드라이버 `mode="pitch"` 기본, `"w"` 는 v2 호환) |
| `shared/build_glute_v3.py` | 빌드 + 불변 검증 |
| `shared/tests/test_glute_skin.py` · `test_glute_squash.py` | 규칙 테스트 11건 추가(총 159) |
| `fc03/regression_shots.sh` · `fc03/compose_regression.py` | 01~04 회귀 렌더·시트 |
| `downloads/formcheck_01_04_glute_v3_regression.png` | 회귀 검수 시트 |

## 4. 재현

```sh
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
cd /workspace/work/avsb/shared
SRC=./formcheck_rig_glute_v2.blend OUT=./formcheck_rig_glute_v3.blend \
  blender -b --factory-startup -noaudio -P build_glute_v3.py
sh /workspace/work/avsb/fc03/regression_shots.sh 01   # 02 · 03 · 04
python3 /workspace/work/avsb/fc03/compose_regression.py
cd /workspace && python3 -m pytest work/avsb/shared/tests -q     # 159 passed
```

## 5. 남은 것 / 확인 필요

- **04번 벤치 둔근 접지**: 0.4 → 21.1 mm (base → v3). 원인은 v3 가 아니라 v1 조형에서
  둔근 후방돌출을 2 cm 줄인 것(rework 18.9 · v2 20.6 · v3 21.1). 앙와위에서 둔근 표면이
  패드 위로 뜬다 — 카메라상 눈에 띄지 않지만 5점 접지 수치는 실패다.
  해결안 ① 조형 목표 z92 13.3→14.2 cm + 03B 압착 +2~3%, ② 앙와위 접촉 압축 드라이버.
- 01·02 는 렌더 스크립트 기본 blend 가 `formcheck_rig_v5.blend` 라, v5 도 v3 로 맞춰 두었다
  (두 파일은 원래 동일 토폴로지·재질).
