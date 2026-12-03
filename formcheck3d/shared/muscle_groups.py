"""muscle_groups — Z-Anatomy(FMA) 파트 이름 → 공용 근육 그룹 분류 (bpy 불필요).

왜: Z-Anatomy 근육계는 683개 파트가 FMA 해부 이름(.l/.r)으로 되어 있어,
`Gluteus maximus muscle.l` 같은 이름에서 부위를 정확히 뽑을 수 있다.
기존 Grab3D 마네킹의 근육군 76그룹보다 해상도가 높고(힘줄·근막·점액낭까지 구분),
하이라이트(주동근/보조근/힘줄) 마스크를 이름으로 지정할 수 있다.

분류 규칙
  KIND: "muscle" | "tendon" | "fascia" | "bursa" | "skip"
    - bursa(점액낭)·sheath(건초)는 표면에 드러나지 않으므로 **형상 이식에서 제외**(skip).
    - tendon/aponeurosis/retinaculum/ligament 는 힘줄 색(3번째 채널)로 쓴다.
  GROUP: 종목별 주동근/보조근을 지정할 수 있는 해부 그룹 이름.

사용
    g, kind = classify("Gluteus maximus muscle.l")  -> ("GLUTES", "muscle")
    mask = group_mask(parts, ["GLUTES", "HAMSTRINGS"])   # zan 파트 라벨 배열에 대한 bool
"""
from __future__ import annotations

import re

# (정규식, 그룹) — 위에서부터 먼저 맞는 것을 쓴다(구체적인 이름을 위에 둔다)
RULES = [
    # --- 둔부
    (r"gluteus maximus", "GLUTES"),
    (r"gluteus medius|gluteus minimus|tensor fasciae latae", "GLUTE_MED"),
    # --- 뒤허벅지
    (r"biceps femoris|semitendinosus|semimembranosus", "HAMSTRINGS"),
    # --- 척추기립근(척추 세로 융기)
    (r"erector spinae|iliocostalis|longissimus|spinalis|multifidus|semispinalis|rotatores|"
     r"interspinales|intertransversarii|levatores costarum", "ERECTOR_SPINAE"),
    # --- 코어(복부·복사근·심부)
    (r"rectus abdominis|external abdominal oblique|internal abdominal oblique|"
     r"transversus abdominis|quadratus lumborum|pyramidalis", "CORE"),
    # --- 가슴
    (r"pectoralis major|pectoralis minor", "CHEST"),
    # --- 삼두
    (r"triceps brachii|(?<!forearm )long head of triceps|lateral head of triceps|"
     r"medial head of triceps|anconeus", "TRICEPS"),
    # --- 이두/위팔
    (r"biceps brachii|brachialis|coracobrachialis", "BICEPS"),
    # --- 어깨(델토이드) — 앞/옆/뒤로 나눈다
    (r"clavicular part of deltoid|anterior .*deltoid", "DELT_ANT"),
    (r"acromial part of deltoid|middle .*deltoid", "DELT_LAT"),
    (r"scapular spinal part of deltoid|posterior .*deltoid", "DELT_POST"),
    (r"deltoid", "DELT_LAT"),
    # --- 광배·등
    (r"latissimus dorsi", "LATS"),
    (r"trapezius|rhomboid|levator scapulae|serratus anterior|thoracodorsal", "TRAPS"),
    (r"infraspinatus|supraspinatus|teres major|teres minor|subscapularis", "ROTATOR_CUFF"),
    # --- 앞허벅지
    (r"rectus femoris|vastus lateralis|vastus medialis|vastus intermedius|sartorius", "QUADS"),
    # --- 내전근
    (r"adductor|gracilis|pectineus|obturator externus", "ADDUCTORS"),
    # --- 종아리
    (r"gastrocnemius|soleus|plantaris|tibialis posterior|fibularis|peroneus|"
     r"flexor hallucis longus|flexor digitorum longus|popliteus", "CALVES"),
    (r"tibialis anterior|extensor digitorum longus|extensor hallucis longus", "TIB_ANT"),
    # --- 아래팔
    (r"brachioradialis|flexor carpi|extensor carpi|flexor digitorum|extensor digitorum|"
     r"flexor pollicis|extensor pollicis|pronator|supinator|palmaris longus|"
     r"flexor digitorum superficialis|flexor digitorum profundus", "FOREARM"),
    # --- 손
    (r"thenar|hypothenar|interossei|lumbrical|adductor pollicis|abductor pollicis|"
     r"flexor pollicis brevis|opponens", "HAND"),
    # --- 목·얼굴(형상 이식 대상 아님)
    (r"sternocleidomastoid|scalenus|longus colli|longus capitis|platysma|"
     r"digastric|masseter|temporalis|occipitofrontalis|orbicularis|zygomaticus|"
     r"risorius|mentalis|nasalis|levator labii|depressor|buccinator|"
     r"auricularis|crico|thyro|stylohyo|mylohyo|geniohyo|genioglossus|"
     r"styloglossus|hyoglossus|palato|tensor veli|levator veli|"
     r"superior rectus|inferior rectus|medial rectus|lateral rectus|oblique", "HEAD_NECK"),
]

# 조직 종류 — 이름 접미로 판정(그룹보다 먼저)
KIND_RULES = [
    (r"bursa", "skip"),
    (r"tendon sheath|synovial sheath|vagina", "skip"),
    (r"fascia|aponeurosis", "fascia"),
    (r"tendon|retinaculum|ligament|raphe", "tendon"),
]

# 형상 이식에서 제외하는 그룹(표면에 드러나지 않거나, 머리·손은 MH 피부를 그대로 쓴다)
NO_GRAFT = {"HEAD_NECK", "HAND", "skip"}


def _strip_side(name):
    n = re.sub(r"\.(l|r)$", "", name.strip())
    return n


def classify(part):
    """Z-Anatomy 파트 이름 → (group, kind).

    조직 종류가 근육이 아니면(근막·힘줄·점액낭) 근육 그룹을 주지 않는다.
    그래야 "Deltoid fascia" 가 델토이드 근육으로 라벨되지 않는다.
    """
    n = _strip_side(part).lower()
    kind = "muscle"
    for pat, k in KIND_RULES:
        if re.search(pat, n):
            kind = k
            break
    if kind in ("fascia", "skip"):
        return kind.upper(), kind
    if kind == "tendon":
        return "TENDON", kind
    for pat, g in RULES:
        if re.search(pat, n):
            return g, kind
    return "OTHER", kind


def classify_all(parts):
    return [classify(p) for p in parts]


def group_ids(parts, groups):
    """파트 이름 목록 → bool 배열(groups 중 하나에 속하면 True)."""
    gs = {g.upper() for g in groups}
    return [classify(p)[0] in gs for p in parts]


def kind_ids(parts, kinds):
    ks = {k.lower() for k in kinds}
    return [classify(p)[1] in ks for p in parts]


def summarise(parts):
    """분류 커버리지 점검용 — 그룹별 파트 수."""
    from collections import Counter
    c = Counter(classify(p)[0] for p in parts)
    k = Counter(classify(p)[1] for p in parts)
    return dict(groups=dict(sorted(c.items(), key=lambda kv: -kv[1])), kinds=dict(k))
