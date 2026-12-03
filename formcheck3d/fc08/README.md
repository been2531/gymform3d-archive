# formcheck 08 standing curl — 바벨 컬 (A 팔꿈치 드리프트 / B 팔꿈치 고정, 2026-12-02)

`shared/exercise_catalog_db.json` **08 curl_stand** 스펙 구현. 시리즈 8번째 카드.

| | 구성 |
|---|---|
| 변수 | 상완(어깨 굴곡) — A 31.5° / B 5.5° (카탈로그 범위 28~35 · 3~8) |
| 고정 | 손목 회외, 무게(30 kg), 몸통, 무릎, 카메라 · **하단 자세 동일** |
| A 끝 범위 | 팔꿈치 128° (상완이 앞으로 나가 이두가 짧아진 채 끝난다) |
| B 끝 범위 | 팔꿈치 140° (카탈로그 130~145) |
| 손 | 회외 그립(`grip.mode_preset("press")` = 손바닥 위) · 너클 정렬(`prop_ik.twist_hand`) |
| QC | `qc.evaluate(task="hold")` + 컬 전용 항목(상완 전방각·팔꿈치-몸통·끝 범위·손목·바-몸통) |
| 리그 | shared/formcheck_rig.blend · 공용 복장(`mannequin_gear.ensure_gear/sync_gear_hl`) · 스튜디오 조명 |

## A/B — 하단은 같고 상단만 다르다 (실측)

| | A ELBOW DRIFT | B ELBOW PINNED |
|---|---|---|
| 상완 전방각 | **31.5°** | 5.5° |
| 팔꿈치-몸통 거리 | **+142 mm** | +23 mm |
| 끝 범위 팔꿈치 굴곡 | 128° | **140°** |
| 바 높이(축) | 1558 mm | 1482 mm |
| 바 앞 여유(몸통선) | +241 mm | +208 mm |
| CoM 여유 | +76 mm | +91 mm |
| QC | **FAIL** — 상완 전방각 · 팔꿈치 굴곡(의도) | PASS (하단·상단) |

A 는 어깨가 바를 76 mm 더 들어올리고, 팔꿈치가 갈비뼈보다 12 cm 앞에 있다 — 그만큼 이두가
끝 범위에서 짧아진다. 두 변형의 하단은 완전히 같은 자세(팔이 몸 옆, 바가 허벅지)라서
바뀐 것은 **상완 위치 하나**다.

## 파일

- `fc08/solve_08.py` → `specs_08.json` · `_qc08.json` (QC 4변형 + phases)
- `fc08/render08.py` — 공용 `shared/render_hold.py` 호출 래퍼(side | three | front | hand)
- `fc08/compose08.py` → `downloads/formcheck_08_curl.png` (4400×2560) · `_card.png` (1080×1920)
- 테스트: `shared/tests/test_curl_rdl.py`

## 재현

```sh
cd /workspace/work/avsb/fc08 && python3 solve_08.py
export LD_LIBRARY_PATH=/workspace/work/avsb/tools/xlibs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export DENOISE=0 SIDE_YAW=30   # OIDN 은 동시 렌더에서 메모리 초과가 난다(샘플 40~48로 대체)
BL=/workspace/tools/blender-4.5.17-linux-x64/blender
for v in 08A_bottom 08A_top 08B_bottom 08B_top; do
  $BL -b --factory-startup -noaudio -P ../shared/render_hold.py -- specs_08.json $v side shots/s$v.png 40 $v full
done
$BL -b ... -P ../shared/render_hold.py -- specs_08.json 08B_top three shots/t08B_top.png 40 08B_top upper
$BL -b ... -P ../shared/render_hold.py -- specs_08.json 08B_top hand  shots/hand08B_top.png 40 08B_top upper
python3 compose08.py
```

## 복장·카메라 규약

- 복장은 공용 `mannequin_gear.ensure_gear(mesh, arm)` / `sync_gear_hl(mesh)` 두 줄로만 붙는다(종목별 복장 코드 없음).
  2026-12-02 확정 복장(민무늬 두부 · 차콜 숏 비니 · 심리스 쿼드 쇼츠)이 공용 블렌드에 구워져 있다.
- 측면 컷은 `SIDE_YAW=30` — 0~16° 에서는 바의 판(플레이트)이 몸통·무릎 앞을 지나 자세를 가린다.
  30° 에서 판이 몸에서 벗어나 상완·무릎이 보인다. 시트의 각도 수치는 **모델 실측값**이지 화면 투영값이 아니다.
- `DENOISE=0` + 24~48 샘플 — OIDN 은 동시 렌더에서 메모리 초과가 난다.

## 남은 한계

- ~~char1 에 이두·삼각근 전용 버텍스 그룹이 없다~~ → **2026-12-03 추가**: hl 이 A 빨강 `DELT_ANT`,
  B 초록 `BICEPS`(전용 마스크)다. 상완 전체를 칠하던 rev.1 과 달리 삼두·상완 끝은 꺼져 있고,
  이두는 상완 앞면만 덮는다. ¾·손 1:1 컷에서 초록 띠가 팔 앞쪽에 붙어 보인다(측면은 판이 일부 가린다).
- 회외 그립의 손목이 모델상 ~40° 폄으로 보인다. `pose_v4` 의 `wrist` 값은 손 방향만 바꾸고 손바닥
  법선 정렬(회외)은 그대로라 수치상 중립(0°)이지만, 렌더 실루엣은 손목이 젖혀 보인다 — 07 로우와 같은
  리그 한계다(손 메시 조형).
- 바(올림픽 2.2 m)의 판이 몸통·얼굴 앞을 지나 측면 컷에서 일부를 가린다. 그립 폭이 좁아 판이 몸에
  가까운 것이 원인이며, 실제 바벨 컬 사진과 같은 구도다.
