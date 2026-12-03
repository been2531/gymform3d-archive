"""하이브리드 마네킹(공용) 회귀 — 근육 분류 · 3색 코딩 셰이더 규칙 · 자산 정합성.

bpy 없이 돌 수 있는 것만 검사한다(렌더·리그 생성은 build_hybrid.py 몫).
"""
import json
import math
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import muscle_groups as MG      # noqa: E402
import body_material as BM      # noqa: E402


# ---------------------------------------------------------------- 근육 분류
@pytest.mark.parametrize("part,group", [
    ("Gluteus maximus muscle.l", "GLUTES"),
    ("Long head of biceps femoris.r", "HAMSTRINGS"),
    ("Semitendinosus.l", "HAMSTRINGS"),
    ("Iliocostalis thoracis.l", "ERECTOR_SPINAE"),
    ("Sternocostal head of pectoralis major muscle.l", "CHEST"),
    ("Lateral head of triceps brachii.r", "TRICEPS"),
    ("Clavicular part of deltoid muscle.l", "DELT_ANT"),
    ("Acromial part of deltoid muscle.r", "DELT_LAT"),
    ("Scapular spinal part of deltoid muscle.l", "DELT_POST"),
    ("Latissimus dorsi.r", "LATS"),
    ("Rectus abdominis muscle.l", "CORE"),
    ("Vastus lateralis.l", "QUADS"),
    ("Gastrocnemius medial head.l", "CALVES"),
])
def test_muscle_groups_key_parts(part, group):
    assert MG.classify(part)[0] == group


@pytest.mark.parametrize("part,kind", [
    ("Calcaneal tendon.l", "tendon"),
    ("Tendon of quadriceps femoris.r", "tendon"),
    ("Lateral patellar retinaculum.l", "tendon"),
    ("Thigh fascia.l", "fascia"),
    ("Deltoid fascia.r", "fascia"),
    ("(Iliopectineal bursa).l", "skip"),
    ("Sciatic bursa of gluteus maximus muscle.r", "skip"),
])
def test_muscle_kinds(part, kind):
    assert MG.classify(part)[1] == kind


def test_fascia_is_not_labelled_as_its_muscle():
    """근막은 이름에 'deltoid' 가 들어도 델토이드 근육으로 라벨되면 안 된다(실측 버그)."""
    assert MG.classify("Deltoid fascia.l")[0] != "DELT_LAT"
    assert MG.classify("Thigh fascia.l")[0] == "FASCIA"


def test_group_ids_subset():
    parts = ["Gluteus maximus muscle.l", "Biceps femoris.l", "Iliocostalis cervicis.l"]
    assert MG.group_ids(parts, ["GLUTES"]) == [True, False, False]
    assert MG.group_ids(parts, ["GLUTES", "HAMSTRINGS", "ERECTOR_SPINAE"]) == [True, True, True]
    assert MG.kind_ids(["Calcaneal tendon.l"], ["tendon"]) == [True]


# ---------------------------------------------------------------- 3색 코딩
def test_coding_has_three_distinct_channels():
    ch = dict((k, (emit, tint, gain)) for k, emit, tint, gain in BM.coding_channels())
    assert set(ch) == {"main", "syn", "tendon"}
    assert ch["main"][0][0] > max(ch["main"][0][1], ch["main"][0][2])   # 주동근 = 적색
    assert ch["syn"][0][1] > max(ch["syn"][0][0], ch["syn"][0][2])      # 보조근 = 녹색
    assert ch["tendon"][0][0] > ch["tendon"][0][2]                      # 힘줄 = 호박(적+녹)
    # 세 채널의 발광색이 서로 달라야 '3색'이 성립한다
    assert len({tuple(c[0]) for c in ch.values()}) == 3
    assert ch["main"][2] > ch["tendon"][2]                              # 주동근이 가장 세게


def test_coding_preserves_matte_base():
    cfg = BM.resolve("matte_gray")
    assert BM.is_matte(cfg)                       # 코딩은 베이스 프리셋을 그대로 쓴다
    assert cfg["glow"] == 1.0                     # 발광 배율 1.0(hl 경로 불변)


# ---------------------------------------------------------------- 자산 정합성
HYB = os.path.join(HERE, "formcheck_rig_hybrid.blend")
SKEL = os.path.join(HERE, "skeleton_hybrid.json")
HRIG = os.path.join(HERE, "hand_rig_hybrid.json")
CAL = os.path.join(HERE, "grip_calibration_hybrid.json")


@pytest.mark.parametrize("path", [HYB, SKEL, HRIG, CAL])
def test_hybrid_assets_exist(path):
    # 하이브리드 리그 원본(.blend)은 저장소에 올리지 않는다(.gitignore — 36 MB 바이너리).
    # clone 한 저장소에서는 파일이 없는 것이 정상이므로 skip, 작업 트리에서는 반드시 있어야 한다.
    if path.endswith(".blend") and not os.path.exists(HYB) and \
            os.path.basename(os.path.dirname(HERE)) == "formcheck3d":
        pytest.skip("hybrid blend 는 저장소에 포함하지 않는다(로컬 자산)")
    assert os.path.exists(path), path


def test_hybrid_skeleton_plausible():
    d = json.load(open(SKEL))
    assert d["schema"].startswith("skeleton/formcheck_rig_hybrid")
    rep = d["segments_rep"]
    assert 0.40 <= rep["thigh"] <= 0.55
    assert 0.40 <= rep["shank"] <= 0.55
    assert 0.23 <= rep["upperarm"] <= 0.34
    assert 0.23 <= rep["forearm"] <= 0.34
    for s in ("Left", "Right"):
        f = d["feet"][s]
        assert -0.01 <= f["sole_z"] <= 0.02
        assert 0.18 <= f["sole_len_m"] <= 0.32
    # 본 머리는 1.8 m 몸 안에 있어야 한다(cm 단위가 섞이면 여기서 걸린다)
    for b, rec in d["bones"].items():
        assert max(abs(x) for x in rec["head"]) < 2.2, (b, rec["head"])


def test_hybrid_hand_rig_frames():
    d = json.load(open(HRIG))
    for side in ("Left", "Right"):
        h = d["hands"][side]
        F, N, W = (np.array(h[k], float) for k in ("F", "N", "W"))
        for v in (F, N, W):
            assert abs(np.linalg.norm(v) - 1.0) < 1e-3
        assert abs(float(F @ N)) < 1e-3 and abs(float(N @ W)) < 1e-3     # N 은 F·W 모두에 수직
        assert abs(float(F @ W)) < 0.35                                   # F·W 는 손 모양상 완전 직교는 아니다
        names = [f["name"] for f in h["fingers"]]
        assert names == ["pinky", "ring", "middle", "index"]
        for f in h["fingers"] + [h["thumb"]]:
            assert len(f["joints"]) == 4
            assert all(len(f["bones"]) == 3 for _ in [0])
        # 엄지는 +w 쪽에 있어야 한다(손 프레임 규약)
        tw = (np.array(h["thumb"]["joints"][0]) - np.array(h["wrist"])) @ W
        assert tw > 0


def test_hybrid_grip_calibration():
    d = json.load(open(CAL))
    for side in ("Left", "Right"):
        c = d["hands"][side]
        assert c["palm_n"] < 0                       # 손바닥은 손등 반대(−n)
        assert 0.08 <= c["mcp_u"] <= 0.16
        assert 0.005 <= c["finger_r"] <= 0.02
        assert c["hand_len"] > 0.15
    # 좌우 대칭(같은 손 모델)
    l, r = d["hands"]["Left"], d["hands"]["Right"]
    assert abs(l["mcp_u"] - r["mcp_u"]) < 1e-6
