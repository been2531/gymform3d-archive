# avsb — A vs B 포즈 대결 양산 모듈 (`@formcheck.ink` 2D 포맷)

`@formcheck.ink` 세 번째 포맷. **같은 동작의 두 그림(A/B) 중 어느 쪽이 맞는 폼인지**를 묻고,
정답을 공개하는 11.5초 릴스다. 그림은 **CC0 3D 해부 마네킹 뱅크**(Grab3D `Human Muscles` · grey clay,
`assets/poses3d/*.png`)를 미터 단위로 합성한다 — 같은 인체·같은 카메라·같은 조명에서 **결함 관절만**
바꾼 짝이라 A/B가 공정하다. 이미지 생성 AI 없음. 주제 JSON 1개가 곧 릴스 1편이다.

절차 스틱맨(`poses.py` + `pose_bank.py`)은 뱅크에 없는 포즈의 **폴백**으로 남아 있다.

기구(바벨·덤벨·벤치·풀업바)와 결함 링은 **`anchors`** 에 붙는다. `anchors` 는 PNG 를 내보낸
같은 브라우저 세션에서 읽은 관절 NDC 를 알파 bbox 비율로 바꾼 값이라, 손에 든 바벨이
손에서 떠 보이거나 벤치가 등에서 어긋나는 일이 없다(예전에는 bbox 비율 상수로 찍었다).

**포즈 저작 규칙** — `work/avsb/hq/` (0토큰 검수 도구)
1. `pose_specs2.py` — 14편 × clean/결함의 **각도 사전**. 다리는 `pose_design.leg(drop=, fwd=)`(2본 IK),
   팔은 `arm(up=, fwd=)` 로 **관절 목표점**에서 각도를 푼다. 손으로 각도를 찍지 않는다.
2. `g3d_fk.py` — Grab3D 리그의 FK 를 파이썬으로 재현(관절 월드 좌표, 사이트와 0.5 mm 일치).
   `pose_design.metrics()` 로 발 접지·몸통 기울기·무릎/팔꿈치 각을 수치로 검사한다.
3. `export_payload.py` → Grab3D → 2048px 투명 PNG(`raw2/`).
4. `build_pose_bank2.py` — 알파 크롭·520 px/m 재샘플·`anchors`·`ring` 계산 → `assets/poses3d/` + `poses3d.json`.

```
avsb/
  duels.json             대결 주제 14편 (포즈 짝 · A/B 라벨 · 정답 · 한 줄 이유)
  pose_bank.py           동작 15종 × clean/결함 = 30 포즈 (관절 좌표 + 소품 + 결함 링)
  poses3d.py             3D 뱅크 합성기 (미터 단위 배치 · 기구/점선 링 2D 후처리 · 다크 카드)
  poses3d.json           뱅크 메타 (28장: 파일·실측 w/h(m)·정렬 기준·링·기구·**anchors**·출처)
  assets/poses3d/        28 투명 PNG (14편 × clean/결함, 520 px/m, CC0 1.0)
  poses.py               카드 그림 진입점 — 뱅크에 짝이 있으면 3D, 없으면 잉크 스틱맨
  avsb_lib.py            도화지·타이포·마크·잉크 박스 측정 (브랜드 팔레트)
  typo.py                타이포 로더 — tierlist/typo.py 를 그대로 쓰고, 없으면 사본으로 폴백
  _typo_fallback.py      위 폴백 사본 (tierlist/typo.py 와 같은 글리프·자간·색)
  render_duel.py         주제 1편 → 11.5초 9:16 릴스 MP4 + 레이아웃 JSON
  duel_qc.py             릴스 QC 게이트 (규격·장면·레이아웃·카피·세이프·음량·움직임·루프·포즈)
  batch_duel.py          일괄 생성 + QC + 0.5초 스트립 + 비교 시트
  duel_negative.py       음성 대조군 (정지·정답 삭제·A=B) → **반드시 FAIL**
  toolpaths.py           ffmpeg/ffprobe 경로 해석 (절대경로 하드코딩 없음)
  fonts/                 Archivo Black · Montserrat Black/Bold/SemiBold/Medium (OFL)
  tests/                 pytest (데이터 계약·포즈·레이아웃·타이포)
```

## 타임라인 (11.5초 · 120 BPM · 30fps)

| 구간 | 초 | 화면 |
|------|-----|------|
| QUESTION | 0.0–4.5 | 두 포즈 카드 팝인 · `WHICH REP / COUNTS?` · A/B 라벨 · `COMMENT A OR B BEFORE THE FLIP` |
| PICK | 4.5–7.5 | 카드 디밍 + 맥박 테두리 · `LOCK IT IN` · 3·2·1 카운트다운(틱) · `LAST CALL` |
| REVEAL | 7.5–11.5 | 빨강 링+X / 초록 링+✓ · 카드 확대/디밍 · `ANSWER B` 명패 + 한 줄 이유 → 루프 페이드 |

정답은 A/B에 고르게 섞여 있다(7:7). 한쪽만 정답이면 시청자가 "B만 찍기"로 학습해 댓글이 죽는다.

## 사용

```bash
# 1편 렌더 (1080×1920 · 30fps · 11.5s · h264+AAC · -14 LUFS)
python3 avsb/render_duel.py --ids squat_heels --out output/avsb

# 전편 렌더 + QC
python3 avsb/render_duel.py --all --out output/avsb
python3 avsb/duel_qc.py output/avsb --json output/avsb/qc.json      # 실패 시 exit 1

# 일괄: 렌더 + QC + 0.5초 스트립 + 비교 시트 + 검수용 복사
python3 avsb/batch_duel.py --ids squat_heels,deadlift_back --out output/avsb \
        --strip downloads/formcheck_avsb_strip_{id}.png --strip-step 0.5 \
        --sheet downloads/formcheck_avsb_pipeline_sheet.png \
        --copy-prefix downloads/formcheck_avsb --json output/avsb/qc.json

# 음성 대조군 — 반드시 FAIL 이어야 한다
python3 avsb/duel_negative.py --all --from output/avsb/avsb_squat_heels.mp4 \
        --out output/avsb_negative

# 테스트
python3 -m pytest avsb/tests -q
```

`--strip` 의 `{id}` 는 편 id 로 치환된다. `--copy-prefix` 는 렌더 결과를 `..._ep01.mp4`,
`..._ep02.mp4` 로 복사한다(검수·전달용, 저장소에는 커밋하지 않는다).

## 데이터 계약 (`duels.json`)

```json
{
  "id": "squat_heels",
  "exercise": "SQUAT",
  "index": 1,
  "kicker": "SQUAT · FORM CHECK 01",
  "title_top": "WHICH REP",
  "title_accent": "COUNTS?",
  "slots": {
    "A": {"pose": "squat_bottom", "variant": "heels_lift", "label": "HEELS LIFT"},
    "B": {"pose": "squat_bottom", "variant": "clean",      "label": "FLAT FOOT"}
  },
  "answer": "B",
  "reason": "Heel down, shin vertical."
}
```

* **정답 슬롯은 반드시 `clean` 포즈**, 오답 슬롯은 반드시 결함 변형이다 — 데이터가 곧 판정이고
  QC 가 이 계약을 검사한다(`check_poses`).
* `pose`/`variant` 는 `pose_bank.POSES` 에 실제로 있어야 한다(없으면 렌더 전에 테스트가 잡는다).
* 카피는 렌더 전에 폭을 재서 잘리지 않는지 확인한다(`tests/test_duels.py::test_copy_fits_the_reel`).

## 3D 포즈 뱅크 (`assets/poses3d/` · `poses3d.json`)

Grab3D 3D Pose Maker 의 `Human Muscles` (CC0 1.0) 를 **투명 PNG 2048~4096px · grey clay** 로 내보내
`build_pose_bank.py` 가 알파 bbox 로 잘라 **1 m = 520 px** 로 다시 샘플링한다. 메타에 실측 크기
(`wm × hm`, 미터)가 들어 있어 카드에 그릴 때 **두 장을 하나의 축척 S(px/m)** 로 그린다 → A는 언제나
B와 같은 크기다. 수평 자세(플랭크·푸시업·힙쓰러스트)는 bbox 종횡비로 자동 줌해 카드 폭을 채운다.

* 정렬: `feet`(bbox 아래=지면) · `back`(몸통 중심) · `hands`(풀업 — bbox 위=손)
* 기구: 바벨(deadlift·rdl·ohp) · 덤벨(row·curl) · 벤치(bench·hip thrust) · 풀업바 — bbox 비율 좌표 2D 오버레이
* 결함 링: 주황 점선 원 — bbox 비율 좌표(관절 위치)로 얹는다

ⓒ Grab3D, CC0 1.0 (상업·수정·재배포 무표기). 28장 합계 5.0 MB.

## 포즈 뱅크 (`pose_bank.py`)

좌표계는 **키 1.80 = 1.0** 인 몸 단위(발바닥 y=0):
발목 0.045 · 무릎 0.28 · 힙 0.53 · 어깨 0.79 · 머리중심 0.90.

| 동작 | clean | 결함 |
|------|-------|------|
| squat_bottom | FLAT FOOT | heels_lift (뒤꿈치 들림) |
| squat_front | KNEES TRACK | knee_cave (무릎 안쪽) |
| deadlift_setup | NEUTRAL SPINE | rounded_back (허리 말림) |
| bench_press | GLUTES DOWN | hips_off (힙 뜸) |
| overhead_press | RIBS DOWN | lean_back (허리 젖힘) |
| plank_hold | ONE LINE | hips_sag (힙 처짐) |
| bent_row | TORSO STILL | torso_swing (반동) |
| curl_stand | ELBOWS PINNED | elbow_drift (팔꿈치 전방) |
| rdl_hinge | HIPS BACK | knees_take_over (무릎 먼저) |
| lunge_step | KNEE HOVERS | knee_slam (무릎 쏠림) |
| pushup_rep | ONE LINE | hips_sag |
| hip_thrust | CHIN TUCKED | ribs_flare (갈비 벌어짐) |
| calf_raise | FULL RANGE | half_range |
| lateral_raise | SHOULDERS DOWN | shrug (승모 으쓱) |
| pullup_top | CHIN OVER | half_rep (턱 미달) |

결함 포즈에는 **주황 점선 링**(`RINGS`)이 붙어 어디가 문제인지 짚는다. A/B 두 포즈는
`poses.fit_pair` 가 **합집합 몸 바운딩 박스**로 축척과 지면을 맞춘다 — 바벨처럼 카드보다 긴
소품은 축척 계산에서 빼고 화면 밖으로 잘라낸다(인물이 작아지지 않게).

## QC 게이트 (`duel_qc.py`)

| 게이트 | 기준 |
|--------|------|
| 규격 | 1080×1920 · 30fps · 11.5s ±0.15 · h264 + AAC 48k 스테레오 · 프레임 수 345 ±1 |
| 장면 | question/pick/reveal 3개, 빈틈·겹침 0, 0.5초 비트 그리드, 각 2.5초 이상 |
| 레이아웃 | 모든 잉크 박스 ⊂ 컨테이너 ⊂ 9:16 세이프(64,250,940,1648) ⊂ 3:4 크롭, 겹침 0, 말줄임 0 |
| 카피 | kicker/라벨/`ANSWER x`/이유/핸들/`POSE BANK · n POSES` 가 데이터와 일치 |
| 포즈 | 정답=clean·오답=결함, 두 카드에 잉크 존재(카드 바탕색 대비), **두 카드 픽셀 차이 ≥ 0.8%** |
| 세이프 실측 | 실제 프레임(0.25초 간격)에서 금지 띠 밝은 픽셀 **0** |
| 음량 | EBU R128 -14 LUFS ±0.7 · 트루피크 **≤ -2.0 dBTP**(AAC 인코딩 후 실측) |
| 움직임 | 이동 프레임 ≥ 35% · 멈춘 구간 ≤ 1.0초 |
| 루프 | 첫·마지막 프레임 평균 휘도 < 45 |

음성 대조군(`duel_negative.py`)이 세 가지로 게이트를 검증한다:

| 대조군 | 기대 |
|--------|------|
| static (한 프레임 11.5초 고정) | 움직임/정지 게이트 FAIL |
| noanswer (정답 명패·이유 삭제) | 구조/카피 게이트 FAIL |
| identical (A=B 같은 포즈) | 라벨 계약 + 카드 동일성 FAIL |

## 오디오

120 BPM 드라이 퍼커션(킥·햇·클랩) + 카드 팝 틱 + 카운트다운 3·2·1(음정 상승) + 라이저 +
공개 임팩트/차임. 리버브 없음. AAC 인코딩 뒤 트루피크를 다시 재서 천장을 내리는
`master_for_aac` 로 -14 LUFS · ≤ -2.0 dBTP 를 맞춘다.

## 산출물

* `output/avsb/avsb_<id>.mp4` — 릴스
* `output/avsb/avsb_<id>.duel.layout.json` — 그리기와 QC 가 공유하는 좌표·카피·오디오 실측
* `output/avsb/avsb_<id>_settle_{question,pick,reveal}.png` — 장면 정착 프레임(육안 검수)
* `output/avsb/qc.json` — QC 보고

`output/` 아래 렌더물은 커밋하지 않는다(`.gitignore`).
