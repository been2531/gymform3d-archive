"""프레스 그립(손바닥이 바를 받친다) · 좌우 원판 균일 조명 · 원판 두께 부호.

04번 v2 반려 2건의 회귀를 막는다.
  ① 좌우 원판 색이 다른 결함의 **진짜 원인**은 조명이 아니라 `plate_Right` 원기둥의 depth 가
     음수였던 것(법선이 뒤집혀 순검정). 그 위에 조명도 비대칭 키 한 개였으므로 둘 다 고정한다.
  ② 손이 바를 **거꾸로 걸치면**(손바닥이 아래·옆을 향함) 위치 수치(wrap·contact)는 통과한다.
     방향(손바닥 법선·손목 폄)을 따로 재는 `grip.press_checks` 를 여기서 고정한다.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
FC01 = os.path.join(os.path.dirname(SHARED), "fc01")
for _p in (SHARED, FC01):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipment as EQ      # noqa: E402
import finger_rig5 as F5    # noqa: E402
import grip as GR           # noqa: E402
import lighting as LT       # noqa: E402


# ---------------------------------------------------------------- ① 원판 두께·좌우 대칭
def test_plate_depth_is_positive_on_both_sleeves():
    """오른쪽 슬리브는 x 구간이 음수 방향 → 그냥 빼면 depth 가 음수(원기둥 법선 뒤집힘)."""
    b = EQ.Barbell(plates=[20.0])
    plates = [p for p in b.mesh_primitives() if p["name"].startswith("plate_")]
    assert len(plates) == 2
    for p in plates:
        assert p["length_m"] > 0
        assert p["length_m"] == pytest.approx(EQ.PLATE_SPECS[20.0]["thick_mm"] / 1000.0)


def test_plates_are_mirror_symmetric_about_x0():
    b = EQ.Barbell(plates=[20.0])
    plates = {p["name"]: p for p in b.mesh_primitives() if p["name"].startswith("plate_")}
    L, R = plates["plate_Left_0"], plates["plate_Right_0"]
    assert L["center"][0] == pytest.approx(-R["center"][0])
    assert L["center"][1:] == R["center"][1:]
    assert L["radius_m"] == R["radius_m"]
    assert L["length_m"] == R["length_m"]


# ---------------------------------------------------------------- ② 그립 모드
def test_press_mode_palm_points_up_in_supine_body_frame():
    """누운 자세(`root_pitch=-90`)에서 손바닥 목표가 **월드 위(+z)** 로 되돌아와야 한다."""
    p = GR.mode_preset("press", root_pitch=-90.0)
    # 몸통 좌표 → 월드: (0,-1,0)_body 가 +z_world (캐릭터가 -y 를 보고 눕는다)
    body = np.array(p["palm"], float)
    # apply_root 와 같은 규약: 몸통 벡터 → 월드 = rot_x(root_pitch) @ v
    world = GR._rot_x(-90.0) @ body
    assert world[2] > 0.95                     # 위(바 쪽)
    assert p["wrist_ext_deg"] == pytest.approx(58.0)      # 손목 폄 = 푸시업의 거울
    assert p["fingers"] == "bar_grip"


def test_pull_mode_is_unchanged_from_03():
    p = GR.mode_preset("pull")
    assert p["palm"] == pytest.approx([0.0, 0.62, -0.78])  # 03 데드리프트가 쓰던 값 그대로
    assert p["wrist_ext_deg"] == 0.0


def test_press_and_pull_differ_in_palm_direction():
    a = np.array(GR.mode_preset("press", root_pitch=-90.0)["palm"], float)
    b = np.array(GR.mode_preset("pull", root_pitch=-90.0)["palm"], float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    assert float(a @ b) < 0.5          # 서로 다른 쪽을 향한다


def test_press_check_rejects_hanging_grip_and_accepts_press_grip():
    """위치 수치가 같아도 손바닥이 바를 받치지 않으면 FAIL 이어야 한다."""
    m = dict(grip_contact_mm=1.0, thumb_clear_mm=2.0, finger_r_mm=11.0)
    bar = (0.0, 0.0, 0.30)
    palm_pt = (0.0, 0.0, 0.28)
    # (a) 손바닥이 바를 받친다 — 법선 +z
    ok = GR.press_checks(m, palm_normal=(0, 0, 1), bar_point=bar, palm_point=palm_pt,
                         wrist_ext_deg=45.0)
    by = {c["name"].split("(")[0]: c for c in ok}
    assert all(c["level"] == "PASS" for c in ok), [c for c in ok if c["level"] != "PASS"]
    # (b) v1 처럼 손바닥이 발 쪽(수평)을 향한다 — 위치는 그대로
    bad = GR.press_checks(m, palm_normal=(0, -1, 0), bar_point=(0.0, 0.014, 0.28),
                          palm_point=palm_pt, wrist_ext_deg=0.0)
    assert any(c["level"] == "FAIL" for c in bad)
    names = {c["name"]: c["level"] for c in bad}
    assert names["그립 손바닥이 바를 받침(palm·up)"] == "FAIL"


def test_press_check_flags_overextended_wrist():
    m = dict(grip_contact_mm=1.0, thumb_clear_mm=2.0, finger_r_mm=11.0)
    out = GR.press_checks(m, palm_normal=(0, 0, 1), bar_point=(0, 0, 0.3), palm_point=(0, 0, 0.28),
                          wrist_ext_deg=95.0)
    by = {c["name"]: c for c in out}
    assert by["그립 손목 폄"]["level"] == "FAIL"


def test_anchor_pad_moves_bar_off_palm():
    """pad_m 은 손바닥 연부 압착 여유 — 앵커를 손바닥면 쪽으로 pad 만큼 당긴다."""
    g = GR.HandRig()
    a0 = g.anchor_local("Left", 0.014)
    a1 = g.anchor_local("Left", 0.014, pad_m=0.006)
    assert np.linalg.norm(a1 - a0) == pytest.approx(0.006, abs=1e-6)


def test_anchor_world_accepts_pad():
    g = GR.HandRig()
    side = "Left"
    w = g.frame(side)["wrist"]
    d = np.array([0.0, 0.0, 0.0, 1.0])
    a0 = GR.anchor_world(g, side, w, d, 0.014)
    a1 = GR.anchor_world(g, side, w, d, 0.014, pad_m=0.006)
    assert np.linalg.norm(a1["point"] - a0["point"]) == pytest.approx(0.006, abs=1e-6)


# ---------------------------------------------------------------- ③ 손가락별 굽힘
def test_finger_scale_dict_is_accepted_by_pose_d():
    """F5.pose_D 가 손가락별 스케일 dict 를 받아야 한다(짧은 소지가 바를 뚫는 결함의 해법)."""
    g = GR.HandRig()
    data = g.data("Left")
    dq = np.array([0.0, 0.0, 0.0, 1.0])
    uni = F5.pose_D(dq, data, preset="bar_grip", scale=0.9, side="Left")
    per = F5.pose_D(dq, data, preset="bar_grip",
                    scale={"index": 0.9, "middle": 0.9, "ring": 0.9, "pinky": 0.9, "thumb": 0.9},
                    side="Left")
    for k in uni:
        assert np.allclose(uni[k], per[k], atol=1e-6)
    bent = F5.pose_D(dq, data, preset="bar_grip", scale={"pinky": 0.4}, side="Left")
    assert not np.allclose(bent[F5.bone_names("Left")[0]], uni[F5.bone_names("Left")[0]])


def test_press_grip_preset_adducts_thumb():
    """press_grip 은 엄지를 바 쪽으로 모아 바를 감싼다(bar_grip 은 옆으로 벌어진다)."""
    a = F5.PRESETS["press_grip"]
    b = F5.PRESETS["bar_grip"]
    assert a["tabd"] > b["tabd"]
    assert a["mcp"] == b["mcp"] and a["pip"] == b["pip"]   # 네 손가락 굽힘은 그대로


def test_fit_fingers_returns_bounded_scales():
    g = GR.HandRig()
    side = "Left"
    wrist = g.frame(side)["wrist"]
    hand_D = np.array([0.0, 0.0, 0.0, 1.0])
    bar_pt = g.anchor_local(side, 0.014)
    out = GR.fit_fingers(g, side, wrist, hand_D, bar_pt, np.array([1.0, 0.0, 0.0]), 0.014,
                         preset="bar_grip", base_scale=0.92, iters=10)
    assert set(out) == {"index", "middle", "ring", "pinky", "thumb"}
    for k, v in out.items():
        assert 0.30 * 0.92 - 1e-9 <= v <= 1.15 * 0.92 + 1e-9


# ---------------------------------------------------------------- ④ 좌우 균일 조명
def test_studio_lights_are_mirror_symmetric():
    """기구가 x 대칭이므로 조명도 x 대칭이어야 좌우 원판이 같은 복사량을 받는다."""
    sp = LT.preset_spec("studio")
    locs = []
    for L in sp["lights"]:
        locs.append(tuple(L["loc"]))
        if L.get("mirror"):
            locs.append((-L["loc"][0], L["loc"][1], L["loc"][2]))
    for loc in locs:
        if not L.get("mirror") and abs(loc[0]) > 1e-9:
            continue
    # mirror 등은 정확히 쌍으로 존재
    mirrored = [tuple(L["loc"]) for L in sp["lights"] if L.get("mirror")]
    for loc in mirrored:
        assert (-loc[0], loc[1], loc[2]) in locs
    # 짝이 아닌 등은 x=0 위에 있어야 한다(좌우를 기울이지 않는다)
    for L in sp["lights"]:
        if not L.get("mirror"):
            assert abs(L["loc"][0]) < 1e-9
    # 앰비언트가 사실상 0 이면 어떤 면은 순검정으로 떨어진다(v1 이 0.0035 였다)
    assert sum(sp["ambient"]["color"]) / 3.0 >= 0.05


def test_project_ortho_center_and_scale():
    cam = dict(ortho=2.0, yaw=0.0, pitch=0.0, target=[0.0, 0.0, 0.0])
    pts, ppu = LT.project_ortho(cam, [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], (1000, 800))
    assert ppu == pytest.approx(500.0)              # max(W,H)/ortho
    assert pts[0] == pytest.approx((500.0, 400.0))
    assert pts[1][0] > pts[0][0]                    # +y 가 화면 오른쪽


def test_plate_tone_delta_on_synthetic_image(tmp_path):
    from PIL import Image
    import numpy as np

    img = np.zeros((200, 400), dtype=np.uint8)
    img[:, :200] = 60          # 왼쪽 원판
    img[:, 200:] = 60          # 오른쪽 원판 — 같으면 Δ 0
    p = tmp_path / "eq.png"
    Image.fromarray(img).save(p)
    discs = [dict(side="Left", cx=100, cy=100, r_px=60), dict(side="Right", cx=300, cy=100, r_px=60)]
    out = LT.plate_tone(str(p), discs)
    assert out["delta_mean"] == pytest.approx(0.0, abs=1e-9)
    assert out["ok"] is True

    img2 = img.copy()
    img2[:, 200:] = 120
    p2 = tmp_path / "ne.png"
    Image.fromarray(img2).save(p2)
    out2 = LT.plate_tone(str(p2), discs)
    assert out2["delta_mean"] == pytest.approx(60.0, abs=1.0)
    assert out2["ok"] is False
