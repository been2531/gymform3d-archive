# tierlist — 등급표(티어 리스트) 양산 모듈

`@formcheck.ink` 2번 포맷(고정 템플릿 등급표)을 **주제 JSON 1개 = 카드 1장 / 릴스 1편**으로 양산한다.
렌더는 로컬 `skia` + `typo.py`만 쓰므로 **0토큰·오프라인**이고, 글자 크기 자동 축소·2줄 줄바꿈·
말줄임을 적용한 뒤 **실제 래스터 글리프의 잉크 박스**를 측정해 `*.layout.json`에 남긴다.
QC 게이트가 그 JSON과 PNG·MP4를 대조한다.

2026-11-28 v2: 6초 등급표만으로는 "이유를 말하지 않는 계정"이 되므로, **S·F 해설 컷을 붙인
13.5초 릴스**(12~15초 규격)로 확장했다. 한 줄 해설(`s_why`/`f_why`)은 데이터로 박아
`tierlist_copy.py`가 15종 전량을 자동 생성·검증한다.

```
tierlist/
  tierlist_gen.py          주제 JSON → 1080×1920 PNG (+ 15장 전체 시트, 4.5초 줌 MP4)
  tierlist_reel.py         주제 JSON → 13.5초 9:16 릴스 MP4 (등급표·S 컷·F 컷·CTA, 드라이 비트, -14 LUFS)
  tierlist_copy.py         s_why/f_why 자동 생성(뱅크+폴백)·검증 → topics.json에 기록
  tierlist_qc.py           카드 QC (넘침/겹침/카피/핸들 + s_why/f_why 계약)
  tierlist_reel_qc.py      릴스 QC (12~15초 규격/장면·비트/세이프영역/겹침/음량/움직임/루프)
  tierlist_negative.py     카드 QC 음성 대조군(일부러 깨뜨린 카드) — 반드시 FAIL
  tierlist_reel_negative.py 릴스 QC 음성 대조군(정지 1장 / 해설 컷 삭제) — 반드시 FAIL
  topics.json              주제 큐 15편 (브랜드 핸들 + s_why/f_why + why_source)
  typo.py                  타이포 문법(대문자 헤비·자간·오렌지 액센트) + 폰트 로더
  toolpaths.py             ffmpeg/ffprobe 경로 해석 (절대경로 하드코딩 없음)
  fonts/                   Archivo Black, Montserrat Black/Bold/SemiBold/Medium (OFL)
```

## 사용

```bash
# 0) 해설 카피 채우기/검사 (뱅크 15종 → topics.json, 새 주제는 note 기반 폴백)
python3 tierlist/tierlist_copy.py --queue tierlist/topics.json --write
python3 tierlist/tierlist_copy.py --queue tierlist/topics.json --check

# 카드 15장 + 전체 시트 → output/tierlist/tierlist_<id>.png (+ .layout.json)
python3 tierlist/tierlist_gen.py --out output/tierlist \
        --all-sheet downloads/formcheck_tierlist_15_all_sheet.png --cols 5

# 일부만 / 핸들 일괄 변경
python3 tierlist/tierlist_gen.py --ids neck_posture,pre_workout --handle @other.account

# 카드 QC (넘침 0·겹침 0·카피·핸들·s_why/f_why, 실패 시 exit 1)
python3 tierlist/tierlist_qc.py output/tierlist --json output/tierlist/qc.json \
        --queue tierlist/topics.json --handle @formcheck.ink

# 릴스 3편 (13.5초 · 1080×1920 · 30fps · -14 LUFS)
python3 tierlist/tierlist_reel.py --ids neck_posture,sleep_recovery,pre_workout \
        --out output/tierlist_reel --strip /path/strip_{id}.png --strip-step 0.5

# 릴스 QC (실패 시 exit 1)
python3 tierlist/tierlist_reel_qc.py output/tierlist_reel --json output/tierlist_reel/qc.json \
        --queue tierlist/topics.json

# 음성 대조군 → 반드시 FAIL 이어야 한다
python3 tierlist/tierlist_negative.py && python3 tierlist/tierlist_qc.py output/tierlist_negative
python3 tierlist/tierlist_reel_negative.py            # 정지 1장 13.5초 → 움직임 FAIL
python3 tierlist/tierlist_reel_negative.py --mode nocut \
        --from output/tierlist_reel/tierlist_reel_neck_posture.reel.layout.json   # 해설 컷 삭제 → 구조/카피 FAIL
python3 tierlist/tierlist_reel_qc.py output/tierlist_reel_negative --queue tierlist/topics.json
python3 tierlist/tierlist_reel_qc.py output/tierlist_reel_nocut   --queue tierlist/topics.json
```

## 주제 JSON 스키마

```json
{"version": 2,
 "handle": "@formcheck.ink",
 "topics": [{
  "id": "neck_posture",
  "kicker": "PROTOCOL 01 · WHAT ACTUALLY WORKS",
  "title_main": "TIER", "title_accent": "LIST",
  "subtitle": "NECK & POSTURE · 7 HABITS",
  "cta": "SAVE THIS",
  "items": {"S": [{"name": "CHIN TUCK", "note": "10 sec, realigns the whole neck"}, ...],
            "A": [...], "B": [...], "C": [...], "F": [...]},
  "s_why": "10 seconds an hour resets the joint your phone rounds forward.",
  "f_why": "A brace holds you up, so your own muscles stop showing up.",
  "why_source": "bank"
 }]}
```

* 항목은 **정확히 7개**, 등급은 `S/A/B/C/F`, 한 등급에 최대 2개(카드 폭 자동 계산).
* **해설 카피**: `s_why` = `items["S"][0]`(S 1위)의 이유, `f_why` = `items["F"][-1]`(F 최악)의 이유.
  영어 ASCII 한 줄, 6~14 단어·96자 이내, 주제 간 중복 금지, 카드 note 문장을 그대로 반복하지 않는다.
  `tierlist_copy.py`가 `WHY_BANK`(15종 검수본) → 없으면 note 기반 폴백으로 채우고 `why_source`에 표시한다.
* **하단 핸들**: `topics.json`의 `handle` → 주제별 `handle` → `--handle` 순으로 덮어쓴다.
  기본값은 `tierlist_gen.DEFAULT_HANDLE`(`@formcheck.ink`).
* **카피 일관성**: `subtitle`의 마지막 숫자는 실제 항목 수와 같아야 하고(예: `· 7 HABITS`),
  `kicker`의 `PROTOCOL NN`은 큐 순서와 같아야 한다. 어긋나면 `tierlist_qc.py`가 FAIL.

## 릴스 타임라인 (v2, 13.5초 = 120 BPM 27박)

| 구간 | 장면 | 내용 |
|---|---|---|
| 0.0 – 5.5 s | `list` | 훅 타이틀 슬램 → S→A→B→C→F 0.5초 간격 팝인 → S 타일 호흡 → "WHY EACH ONE WINS" |
| 5.5 – 8.5 s | `s` | S티어 1위 이름 + **왜 1위인지 한 줄**(`s_why`) + 그 아이템의 카드 note + S~F 미니 타일 |
| 8.5 – 11.5 s | `f` | F티어 최악 이름 + **왜 최악인지 한 줄**(`f_why`) + 카드 note |
| 11.5 – 13.5 s | `cta` | SAVE THIS + FOLLOW FOR MORE PROTOCOLS + `@formcheck.ink` |

* 장면 경계는 모두 0.5초 비트 그리드 위(5.5 / 8.5 / 11.5 / 13.5) → 컷이 킥에 떨어진다.
* 사운드: 킥(매 박) · 햇(8분) · 클랩(2·4박) · 틱(행 착지) · 임펙트(장면 시작) · 라이저. **리버브 없음**.
* 하단 진행 바(0→13.5초) + 3초 주기 라이트 글로우 + 비트 바운스로 정지 프레임을 없앤다.
* 마지막 0.15초에 화면이 어두워지고(평균 휘도 ~21) 첫 프레임(19.9)과 이어져 **루프**가 튀지 않는다.

## QC 계약 — 카드 (`tierlist_qc.py`)

| 검사 | 기준 |
|---|---|
| 규격 | PNG 1080×1920, >40 KB |
| 구조 | 7개 아이템 그룹(name/note 쌍), kicker·title×2·subtitle·cta·handle 존재 |
| 카피 | subtitle 숫자 = 항목 수, PROTOCOL 번호 = 큐 순서, 핸들 = 브랜드 |
| 해설 카피 | 15종 전량 `s_why`/`f_why` 존재, ASCII 한 줄, 6~14단어·≤96자, 중복 0, 카드 note 반복 0 |
| 넘침 | 모든 텍스트 잉크 박스 ⊂ 카드 컨테이너 ⊂ 안전영역(48 px) |
| 겹침 | 잉크 박스끼리 교차 면적 0 px² (카드 컨테이너끼리도) |
| 실측 | 각 박스 안 실제 잉크 픽셀 존재 (분산 ≥ 6) |
| 최소 크기 | item_name ≥ 24 px, item_note ≥ 22 px |
| 말줄임 | `truncated` 런 0개 |

## QC 계약 — 릴스 (`tierlist_reel_qc.py`)

릴스는 카드와 **좌표 기준이 다르다**(인스타 UI가 덮는 영역을 피해 설계).

* 9:16 UI 세이프: x 64~940(우측 액션 아이콘 열), y 250~1648(상단/하단 UI)
* 3:4 피드 크롭: 1080×1920 중앙 1080×1440 → y 240~1680

| 검사 | 기준 |
|---|---|
| 규격 | 1080×1920 · 30 fps · **12~15 s** · h264 + aac 48 kHz 스테레오 · 프레임 수 일치 |
| 장면 | list/s/f/cta 4개가 0~dur까지 빈틈·겹침 없이, 모든 경계가 120 BPM 그리드(±0.02 s) |
| 구조 | 해설 컷 2개에 meta/tag/name/why/note 각각 존재, kicker·title×2·subtitle·hint·cta·cta_tag·follow·handle 존재 |
| 레이아웃 | 모든 잉크 박스 ⊂ 컨테이너 ⊂ 세이프영역(이동 여유 2.5 px), **동시 노출 요소끼리만** 겹침 0, 말줄임 0 |
| 카피 | (`--queue`) 컷 이름 = S 1위·F 최악, 컷 이유 = `s_why`·`f_why`, 태그 = `S TIER`/`F TIER` |
| 핸들 | `@formcheck.ink` (또는 지정 브랜드) |
| 실측 잉크 | 장면별 정착 프레임(`_settle_*.png`)에 각 박스 잉크 픽셀 존재 |
| 세이프 실측 | 실제 프레임 픽셀에서 금지 띠(상단/하단/좌/우 아이콘 열) 밝은 픽셀 **0** (0.25 s 간격 53프레임) |
| 음량 | EBU R128 통합 **-14 LUFS ±0.7**, 트루피크 ≤ -1.0 dBTP (AAC 인코딩 후 실측) |
| 움직임 | 이동 프레임 ≥ 35%, 멈춘 구간 ≤ 1.0 s |
| 루프 | 첫 프레임·마지막 프레임 평균 휘도 < 45 (컷 없이 이어짐) |

## 실측 (2026-11-28, 이 작업 환경)

* 카드 15장 생성 **약 20 s**, 카드 QC **1.4 s** → **15/15 PASS** (넘침 0·겹침 0) · 해설 카피 **15/15 PASS**.
* 15장 전체 시트: `downloads/formcheck_tierlist_15_all_sheet.png` (5×3).
* 카드 음성 대조군: overflow 8박스 / overlap 11면적 → **FAIL(exit 1)**.
* 릴스 3편: 1080×1920 · 30 fps · **13.50 s** · 405프레임 · h264 High + AAC 48k 스테레오 · 약 **4.2 MB**.
  * 편당 렌더 **113~131 s**(렌더+음량 정규화+인코딩, CPU). 그중 AAC 트루피크 보정 라운드가 약 35 s.
  * 실측 음량 **-14.1 LUFS**, 트루피크 **-2.8 dBTP**(AAC 후, 리미터 천장 -3.95 dB), 이동 프레임 58~60%, 최장 정지 0.30 s.
  * 세이프영역 실측 누출 **0 px**(상·하·좌·우 4개 띠, 53프레임 표본). 루프 휘도 19.9 / 21.9.
* 릴스 음성 대조군(정지 1장 13.5초): 이동 0%, 멈춘 구간 13.47 s → **FAIL(exit 1)**.
* 릴스 음성 대조군(해설 컷 삭제): cut_meta/tag/name/why/note 0개 · 카피 불일치 → **FAIL(exit 1)**.
* 샘플 3편: `downloads/formcheck_tierlist_ep01.mp4`(목/자세), `_ep02.mp4`(수면), `_ep03.mp4`(운동 전).
  0.5초 밀집 스트립 `downloads/formcheck_tierlist_v2_strip_ep01~03.png`,
  3편×4장면 비교 시트 `downloads/formcheck_tierlist_v2_3ep_compare.png`.

## 의존성

`python-skia`(skia), `pillow`, `numpy`, `scipy`(오디오 필터·리샘플), `ffmpeg`(MP4 경로).
ffmpeg/ffprobe는 `FFMPEG`/`FFPROBE` 환경변수 → PATH → 저장소 기준 `../../bin/` 순으로 찾는다.
폰트는 패키지 내 `fonts/`(없으면 `TIERLIST_FONT_DIR` → `../../research/fonts`).
QC 임시 프레임은 `/tmp`가 아니라 **출력 폴더 안**(`.reelqc_*`)에 만든다(작은 tmpfs 환경에서 53프레임이 넘침).
