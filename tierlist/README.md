# tierlist — 등급표(티어 리스트) 양산 모듈

`@gymform.3d` 2번 포맷(고정 템플릿 등급표)을 **주제 JSON 1개 = 카드 1장**으로 양산한다.
렌더는 로컬 `skia` + `typo.py`만 쓰므로 **0토큰·오프라인**이고, 글자 크기 자동 축소·2줄 줄바꿈·
말줄임을 적용한 뒤 **실제 래스터 글리프의 잉크 박스**를 측정해 `*.layout.json`에 남긴다.
`tierlist_qc.py`는 그 JSON과 PNG를 대조해 **넘침 0 · 겹침 0**을 검사한다.

```
tierlist/
  tierlist_gen.py     주제 JSON → 1080×1920 PNG (+ 선택: 4.5초 MP4 줌/사운드)
  tierlist_qc.py      넘침/겹침/규격 QC 게이트 (실패 시 exit 1)
  tierlist_negative.py QC 게이트용 음성 대조군(일부러 깨뜨린 카드)
  topics.json        주제 큐 15편
  typo.py             타이포 문법(대문자 헤비·자간·오렌지 액센트) + 폰트 로더
  fonts/              Archivo Black, Montserrat Black/Bold/SemiBold/Medium (OFL)
```

## 사용

```bash
# 전체 큐 → output/tierlist/tierlist_<id>.png (+ .layout.json)
python3 tierlist/tierlist_gen.py

# 일부만
python3 tierlist/tierlist_gen.py --ids neck_posture,pre_workout

# QC 게이트 (넘침 0·겹침 0, 실패 시 exit 1)
python3 tierlist/tierlist_qc.py output/tierlist --json output/tierlist/qc.json

# MP4 (4.5초, 1080×1920 30fps, 미세 줌 + 합성 사운드)
python3 tierlist/tierlist_gen.py --ids pre_workout --mp4

# 음성 대조군 → 반드시 FAIL 이어야 한다
python3 tierlist/tierlist_negative.py
python3 tierlist/tierlist_qc.py output/tierlist_negative    # exit 1
```

## 주제 JSON 스키마

```json
{"topics": [{
  "id": "neck_posture",
  "kicker": "PROTOCOL 01 · WHAT ACTUALLY WORKS",
  "title_main": "TIER", "title_accent": "LIST",
  "subtitle": "NECK & POSTURE · 7 HABITS",
  "cta": "SAVE THIS", "handle": "@gymform.3d",
  "items": {"S": [{"name": "CHIN TUCK", "note": "10 sec, realigns the whole neck"}, ...],
            "A": [...], "B": [...], "C": [...], "F": [...]}
}]}
```

* 항목은 **정확히 7개**, 등급은 `S/A/B/C/F`, 한 등급에 최대 2개(카드 폭 자동 계산).
* 검증 실패(개수·등급 누락·3개 이상)는 생성 전에 `SKIP`으로 걸러진다.

## QC 계약 (`tierlist_qc.py`)

| 검사 | 기준 |
|---|---|
| 규격 | PNG 1080×1920, >40 KB |
| 구조 | 7개 아이템 그룹(name/note 쌍), kicker·title×2·subtitle·cta·handle 존재 |
| 넘침 | 모든 텍스트 잉크 박스 ⊂ 카드 컨테이너 ⊂ 안전영역(48 px) |
| 겹침 | 잉크 박스끼리 교차 면적 0 px² (카드 컨테이너끼리도) |
| 실측 | 각 박스 안 실제 잉크 픽셀 존재 (분산 ≥ 6) |
| 최소 크기 | item_name ≥ 24 px, item_note ≥ 22 px |
| 말줄임 | `truncated` 런 0개 |

## 실측 (2026-11-27, 이 작업 환경)

* 15개 주제 생성: 카드당 약 1.1 s (1080×1920, skia), 전체 15장 **16.3 s** (QC 1.5 s).
* QC: **15/15 cards clean (overflow 0, overlap 0)**.
* 음성 대조군(자동 축소 해제 + 펀치라인 같은 베이스라인): **23 checks failed, exit 1**
  — overflow 8 boxes / overlap 11 areas. `downloads/formcheck_tierlist_overflow_negative.png` 참고.
* MP4 경로: 1080×1920 · 30 fps · 4.50 s · 135 frames · H.264 High + AAC 48k 스테레오 (2.4 MB).

## 의존성

`python-skia`(skia), `pillow`, `numpy`, `ffmpeg`(MP4 경로만, 기본 `/workspace/bin/ffmpeg`, `FFMPEG` 환경변수로 변경).
폰트는 패키지 내 `fonts/`(없으면 `TIERLIST_FONT_DIR` → `/workspace/research/fonts` 순으로 탐색).
