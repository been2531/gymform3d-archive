"""포즈 뱅크 — 모든 변형이 그려지고, 대결 짝이 실제로 다른 그림인지."""
import numpy as np
import skia

import avsb_lib as L
import pose_bank
import poses


def render(name, variant, box=(0, 0, 424, 570)):
    surf = skia.Surface(int(box[2]), int(box[3]))
    c = surf.getCanvas()
    c.clear(skia.Color(*L.PAPER))
    poses.draw_pose(c, name, variant, box=box, pad=16)
    return L.snapshot_rgb(surf)


def test_every_pose_variant_renders_ink():
    for name in pose_bank.POSES:
        for variant in pose_bank.variants(name):
            rgb = render(name, variant)
            paper = np.array([243.0, 236.0, 223.0])
            frac = float((np.abs(rgb - paper).max(axis=2) > 40).mean())
            # 납작한 자세(플랭크·푸시업)는 세로 카드에서 차지하는 면적이 작다
            assert frac > 0.06, f"{name}/{variant}: ink only {frac:.1%}"


def test_fault_variants_carry_a_focus_ring():
    for name in pose_bank.POSES:
        clean = pose_bank.get_pose(name, "clean")
        assert not clean.extra.get("ring"), f"{name}: clean pose must not have a focus ring"
        for variant in pose_bank.fault_variants(name):
            p = pose_bank.get_pose(name, variant)
            assert p.extra.get("ring"), f"{name}/{variant}: fault pose needs a focus ring"


def test_clean_and_fault_differ_visibly():
    for name in pose_bank.POSES:
        for variant in pose_bank.fault_variants(name):
            a = render(name, "clean").astype(np.int16)
            b = render(name, variant).astype(np.int16)
            diff = float((np.abs(a - b).max(axis=2) > 28).mean())
            assert diff > 0.01, f"{name}: clean vs {variant} differ only {diff:.2%}"


def test_pair_shares_scale_and_ground():
    """A·B는 같은 축척·같은 지면이어야 '같은 순간의 두 사람'으로 읽힌다."""
    pa = pose_bank.get_pose("squat_bottom", "heels_lift")
    pb = pose_bank.get_pose("squat_bottom", "clean")
    s1, g1, ca, cb = poses.fit_pair(pa, pb, (0, 0, 876, 570), 16, gap_ref=(28,))
    s2 = poses.fit_pair(pb, pa, (0, 0, 876, 570), 16, gap_ref=(28,))[0]
    assert abs(s1 - s2) < 1e-9, "fit must not depend on A/B order"
    assert 300 < s1 < 1200


def test_body_fit_ignores_overlong_props():
    """바벨처럼 카드보다 긴 소품은 축척 계산에서 빠진다(인물이 작아지지 않게)."""
    p = pose_bank.get_pose("squat_bottom", "clean")
    body = poses.pose_extent(p, props=False)
    full = poses.pose_extent(p, props=True)
    assert full[0] < body[0] and full[2] > body[2]


def test_pose_count_and_registry():
    assert pose_bank.pose_count() == sum(len(pose_bank.variants(n)) for n in pose_bank.POSES)
    assert len(pose_bank.POSES) >= 12
    assert pose_bank.fault_variants("squat_bottom") == ["heels_lift"]
