# tierlist — 등급표(티어 리스트) 양산 모듈

`@formcheck.ink` 2번 포맷(고정 템플릿 등급표)을 **주제 JSON 1개 = 카드 1장 / 릴스 1편**으로 양산한다.
렌더는 로컬 `skia` + `typo.py`만 쓰므로 **0토큰·오프라인**이고, 글자 크기 자동 축소·2줄 줄바꿈·
말줄임을 적용한 뒤 **실제 래스터 글리프의 잉크 박스**를 측정해 `*.layout.json`에 남긴다.
QC 두 게이트(`tierlist_qc.py` / `tierlist_reel_qc.py`)가 그 JSON과 PNG·MP4를 대조한다.

```
tierlist/
  tierlist_gen.py          주제 JSON → 1080×1920 PNG (+ 15장 전체 시트, 4.5초 줌 MP4)
  tierlist_reel.py         주제 JSON → 6.0초 9:16 릴스 MP4 (훅·티어 팝인·스윕·드라이 비트·-14 LUFS)
  tierlist_qc.py           카드 QC 게이트 (넘침/겹침/카피 일관성/핸들)
  tierlist_reel_qc.py      릴스 QC 게이트 (규격/세이프영역/겹침/음량/움직임)
  tierlist_negative.py     카드 QC 음성 대조군(일부러 깨뜨린 카드) — 반드시 FAIL
  tierlist_reel_negative.py 릴스 QC 음성 대조군(정지 1장을 6초로 늘린 MP4) — 반드시 FAIL
  topics.json              주제 큐 15편 (브랜드 기본 핸들 포함)
  typo.py                  타이포 문법(대문자 헤비·자간·오렌지 액센트) + 폰트 로더
  toolpaths.py             ffmpeg/ffprobe 경로 해석 (절대경로 하드코딩 없음)
  fonts/                   Archivo Black, Montserrat Black/Bold/SemiBold/Medium (OFL)
```

## 사용

```bash
# 카드 15장 + 전체 시트 → output/tierlist/tierlist_<id>.png (+ .layout.json)
python3 tierlist/tierlist_gen.py --out output/tierlist \
        --all-sheet /workspace/downloads/formcheck_tierlist_15_all_sheet.png --cols 5

# 일부만 / 핸들 일괄 변경
python3 tierlist/tierlist_gen.py --ids neck_posture,pre_workout --handle @other.account

# 카드 QC (넘침 0·겹침 0·카피·핸들, 실패 시 exit 1)
python3 tierlist/tierlist_qc.py output/tierlist --json output/tierlist/qc.json \
        --queue tierlist/topics.json --handle @formcheck.ink

# 릴스 3편 (6.0초 · 1080×1920 · 30fps · -14 LUFS)
python3 tierlist/tierlist_reel.py --ids neck_posture,sleep_recovery,pre_workout \
        --out output/tierlist_reel --strip /tmp/strip_{id}.png

# 릴스 QC (실패 시 exit 1)
python3 tierlist/tierlist_reel_qc.py output/tierlist_reel --json output/tierlist_reel/qc.json

# 음성 대조군 → 반드시 FAIL 이어야 한다
python3 tierlist/tierlist_negative.py      && python3 tierlist/tierlist_qc.py output/tierlist_negative
python3 tierlist/tierlist_reel_negative.py && python3 tierlist/tierlist_reel_qc.py output/tierlist_reel_negative
```

## 주제 JSON 스키마

```json
{"handle": "@formcheck.ink",
 "topics": [{
  "id": "neck_posture",
  "kicker": "PROTOCOL 01 · WHAT ACTUALLY WORKS",
  "title_main": "TIER", "title_accent": "LIST",
  "subtitle": "NECK & POSTURE · 7 HABITS",
  "cta": "SAVE THIS",
  "items": {"S": [{"name": "CHIN TUCK", "note": "10 sec, realigns the whole neck"}, ...],
            "A": [...], "B": [...], "C": [...], "F": [...]}
 }]}
```

* 항목은 **정확히 7개**, 등급은 `S/A/B/C/F`, 한 등급에 최대 2개(카드 폭 자동 계산).
* **하단 핸들**: `topics.json`의 `handle` → 주제별 `handle` → `--handle` 순으로 덮어쓴다.
  기본값은 `tierlist_gen.DEFAULT_HANDLE`(`@formcheck.ink`).
* **카피 일관성**: `subtitle`의 마지막 숫자는 실제 항목 수와 같아야 하고(예: `· 7 HABITS`),
  `kicker`의 `PROTOCOL NN`은 큐 순서와 같아야 한다. 어긋나면 `tierlist_qc.py`가 FAIL.

## QC 계약 — 카드 (`tierlist_qc.py`)

| 검사 | 기준 |
|---|---|
| 규격 | PNG 1080×1920, >40 KB |
| 구조 | 7개 아이템 그룹(name/note 쌍), kicker·title×2·subtitle·cta·handle 존재 |
| 카피 | subtitle 숫자 = 항목 수, PROTOCOL 번호 = 큐 순서, 핸들 = 브랜드 |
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
| 규격 | 1080×1920 · 30 fps · 5~7 s · h264 + aac 48 kHz 스테레오 |
| 레이아웃 | 모든 잉크 박스 ⊂ 컨테이너 ⊂ 세이프영역(애니메이션 이동 여유 2.5 px 반영), 겹침 0, 말줄임 0 |
| 핸들 | `@formcheck.ink` (또는 지정 브랜드) |
| 실측 잉크 | 정착 프레임(`_final.png`) 각 박스에 잉크 픽셀 존재 |
| 세이프 실측 | 실제 프레임 픽셀에서 금지 띠(상단/하단/좌/우 아이콘 열) 밝은 픽셀 **0** (0.25 s 간격 23프레임) |
| 음량 | EBU R128 통합 **-14 LUFS ±0.7**, 트루피크 ≤ -1.0 dBTP |
| 움직임 | 연속 프레임에서 |Δ|>10 픽셀이 0.2% 이상 바뀐 프레임 ≥ 35%, 멈춘 구간 ≤ 1.0 s |

## 실측 (2026-11-27, 이 작업 환경)

* 카드 15장 생성 **18.2 s**(카드당 약 1.2 s), QC **1.3 s** → **15/15 PASS** (넘침 0·겹침 0).
* 15장 전체 시트: `downloads/formcheck_tierlist_15_all_sheet.png` (1980×2188, 5×3).
* 카드 음성 대조군: overflow 8박스 / overlap 11면적 → **FAIL(exit 1)**.
* 릴스: 1080×1920 · 30 fps · **6.00 s** · 180프레임 · h264 High + AAC 48k 스테레오 · 약 1.15 MB.
  * 편당 생성 **29~45 s**(렌더+음량 정규화+인코딩 포함, CPU), 그중 x264 medium 인코딩이 절반.
  * 실측 음량 **-14.1 LUFS**, 트루피크 **-1.1 dBTP**(EBU R128), 움직임 68~72%, 최장 정지 0.30 s.
  * 세이프영역 실측 누출 **0 px**(상·하·좌·우 4개 띠, 23프레임 표본).
* 릴스 음성 대조군(정지 1장 6초): 움직임 0%, 멈춘 구간 5.93 s → **FAIL(exit 1)**.

## 의존성

`python-skia`(skia), `pillow`, `numpy`, `scipy`(오디오 필터·리샘플), `ffmpeg`(MP4 경로).
ffmpeg/ffprobe는 `FFMPEG`/`FFPROBE` 환경변수 → PATH → 저장소 기준 `../../bin/` 순으로 찾는다.
폰트는 패키지 내 `fonts/`(없으면 `TIERLIST_FONT_DIR` → `../../research/fonts`).
