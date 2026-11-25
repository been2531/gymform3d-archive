"""Side-view boxing poses (facing right, orthodox: far = lead side, near = rear side).
Returns the same joint dict shape as rig.squat_pose plus far-side joints (knee2/ankle2/ball2,
shoulder2/elbow2/wrist2) so a puppet can draw both sides independently."""
from __future__ import annotations

import math

from .rig import Body, add, ankle_from_ball, d, two_bone, SOLE_Y


def _lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def boxing_pose(body: Body, jab: float, cross: float, bounce: float, floor_y: float, cx: float):
    """jab/cross: 0 = guard, 1 = full extension. bounce: -1..1 small knee bounce."""
    L, H = body.L, body.H
    stance = 0.13 * H
    rot = cross  # the cross drives the hips/shoulders forward
    ball_f = (cx + stance * 0.55, floor_y - SOLE_Y * H)
    ball_r = (cx - stance * 0.55, floor_y - SOLE_Y * H)
    ank_f = ankle_from_ball(body, ball_f, 0.0)
    ank_r = ankle_from_ball(body, ball_r, 0.0)   # flat feet (shoe art pins at the ankle)
    leg = L["thigh"] + L["shin"]
    hip = (cx + 0.02 * H + 0.05 * H * rot - 0.015 * H * jab, floor_y - SOLE_Y * H - leg * (0.84 + 0.012 * bounce))
    pick_fwd = lambda c: c[0]
    kf, _ = two_bone(hip, ank_f, L["thigh"], L["shin"], pick=pick_fwd)
    kr, _ = two_bone(hip, ank_r, L["thigh"], L["shin"], pick=pick_fwd)
    lean = 5.0 + 7.0 * rot + 3.0 * jab
    t_ang = 90.0 - lean
    sh = add(hip, d(t_ang), L["torso"])
    sh = (sh[0] + 0.03 * H * rot, sh[1])                               # rear shoulder drives through
    sh_f = (sh[0] + 0.035 * H - 0.03 * H * rot, sh[1] + 0.004 * H)       # lead shoulder (far)
    lumbar = _lerp(hip, sh, 0.45)
    neck = add(sh, d(t_ang + 8.0), L["neck"])
    h_ang = t_ang + 8.0
    head = add(neck, d(h_ang), L["head"])
    reach = (L["upper_arm"] + L["forearm"]) * 0.97
    chin = (neck[0] + 0.07 * H, neck[1] + 0.03 * H)
    guard_r = (chin[0] + 0.01 * H, chin[1] + 0.02 * H)
    guard_f = (chin[0] + 0.07 * H, chin[1] - 0.005 * H)
    tgt_f = (sh_f[0] + reach, sh_f[1] - 0.02 * H)
    tgt_r = (sh[0] + reach, sh[1] - 0.02 * H)
    ease = lambda x: 1 - (1 - max(0.0, min(1.0, x))) ** 3
    wf = _lerp(guard_f, tgt_f, ease(jab))
    wr = _lerp(guard_r, tgt_r, ease(cross))
    down = lambda c: c[1]
    ef, wf = two_bone(sh_f, wf, L["upper_arm"], L["forearm"], pick=down)
    er, wr = two_bone(sh, wr, L["upper_arm"], L["forearm"], pick=down)
    return {"ball": ball_r, "ankle": ank_r, "knee": kr, "hip": hip, "lumbar": lumbar, "shoulder": sh,
            "neck": neck, "head": head, "elbow": er, "wrist": wr, "fingers": wr,
            "ball2": ball_f, "ankle2": ank_f, "knee2": kf, "shoulder2": sh_f, "elbow2": ef, "wrist2": wf,
            "_torso_ang": t_ang, "_head_ang": h_ang}
