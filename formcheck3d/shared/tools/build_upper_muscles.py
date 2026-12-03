"""build_upper_muscles — char1 에 상체 근육 버텍스 그룹 15개를 만든다 (0토큰·결정적).

    blender -b --factory-startup -noaudio -P shared/tools/build_upper_muscles.py
    blender -b --factory-startup -noaudio -P shared/tools/build_upper_muscles.py -- --check
    blender -b --factory-startup -noaudio -P shared/tools/build_upper_muscles.py -- --plot OUTDIR

무엇을 / 왜
  `EXERCISE_BIOMECHANICS_MASTER.md` §7 감사 결과 char1 에는 상체 근육 전용 그룹이 없어서
  hl 이 프록시(LeftArm·LeftShoulder·Spine01 …)로 칠해졌다. 이두·삼두가 같은 그룹이라
  컬 카드(08)의 초록이 상완 전체를 덮고, 대흉근은 쇄골 피부로 칠해졌다.
  여기서 **해부 경계**로 15개 마스크를 만든다(기존 패치 그룹과 같은 이진 마스크, weight 1.0).

  PECS_STERNAL · PECS_CLAVICULAR · LATS · DELT_ANT · DELT_LAT · DELT_POST ·
  TRICEPS · BICEPS · TRAPS_UPPER · TRAPS_MID_LOW · GLUTE_MED          (2026-12-03 11종)
  FOREARM_FLEX · RHOMBOIDS · SERRATUS · ROTATOR_CUFF                  (2026-12-03 2차 4종)

  좌우 구분은 그룹 이름에 넣지 않는다 — `hl` 규칙(카탈로그 region_proxy)이 한 이름으로
  양쪽을 칠하기 때문이다(기존 CORE·GLUTES·ERECTOR_SPINAE 와 같은 규약).

## 등 한 판의 분할 (2026-12-03 2차)

  1차 판은 LATS(x 0.052~0.185)와 TRAPS_MID_LOW(x 0~0.075)를 **따로** 만들었다. 그래서
  x 0.05~0.075 · z 1.20~1.405 띠에서 두 그룹이 같은 정점을 함께 덮었고, 로우(07 B)처럼
  둘을 동시에 켜는 카드에서는 그 띠가 다른 면과 다르게 읽혔다(경계가 두 번 그려진다).

  2차는 등 면을 **한 번만** 나눈다:
    위/아래   = 사선 z_lat(x) (안쪽은 낮고 바깥은 높다 — 광배 상단은 겨드랑이로 올라간다)
    위쪽 안→밖 = 능형(RHOMBOIDS) → 승모 중·하(TRAPS_MID_LOW) → 회전근개(ROTATOR_CUFF)
  경계는 페더 가중치를 **합 1 로 정규화**해 크로스페이드한다. 그래서 두 그룹을 같이 켜도
  겹침 띠가 생기지 않고, 한 그룹만 켜도 경계가 사각으로 끊기지 않는다.

저장: formcheck_rig.blend · formcheck_rig_v5.blend (두 파일은 같은 리그의 사본이다)
"""
from __future__ import annotations

import json
import os
import sys

import bpy
import numpy as np

SHARED = "/workspace/work/avsb/shared"
if SHARED not in sys.path:
    sys.path.insert(0, SHARED)
import upper_back_partition as UBP  # noqa: E402  (순수 numpy — 규칙·테스트 공용)
BLENDS = [os.path.join(SHARED, "formcheck_rig.blend"), os.path.join(SHARED, "formcheck_rig_v5.blend")]

GROUPS = ("PECS_STERNAL", "PECS_CLAVICULAR", "LATS", "DELT_ANT", "DELT_LAT", "DELT_POST",
          "TRICEPS", "BICEPS", "TRAPS_UPPER", "TRAPS_MID_LOW", "GLUTE_MED",
          "FOREARM_FLEX", "RHOMBOIDS", "SERRATUS", "ROTATOR_CUFF")

# 크로스페이드로 이어지는 이웃 — 등 분할 3종 + (광배/승모) 는 서로 맞닿는다.
BACK_SET = ("LATS", "TRAPS_MID_LOW", "RHOMBOIDS", "ROTATOR_CUFF")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def build_masks(co, nr, H, gw):
    """(정점 좌표 m, 법선, 본 머리 좌표 dict, 그룹 가중치 함수) → {그룹: bool 배열}.

    해부 경계는 **본 위치로 만든 국소 좌표계**로 잡는다(포즈와 무관한 rest 형상 기준).
    """
    n = len(co)
    out = {g: np.zeros(n, bool) for g in GROUPS}

    def w(name):
        return gw(name)

    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        P = co * np.array([sx, 1.0, 1.0])          # 왼쪽 기준 좌표계로 접는다
        N = nr * np.array([sx, 1.0, 1.0])
        # --- 팔 국소 좌표계(상완)
        S = H[f"{side}Arm"] * np.array([sx, 1.0, 1.0])
        E = H[f"{side}ForeArm"] * np.array([sx, 1.0, 1.0])
        a = unit(E - S)                            # 어깨 → 팔꿈치 (아래·바깥)
        rel = P - S
        t = rel @ a                                # 상완 축 방향 거리
        rv = rel - np.outer(t, a)
        r = np.linalg.norm(rv, axis=1)
        fwd = np.array([0.0, -1.0, 0.0])           # 몸 정면
        fp = unit(fwd - a * float(fwd @ a))        # 상완 축에 수직인 '앞' 방향
        along_f = np.where(r > 1e-9, (rv @ fp) / np.maximum(r, 1e-9), 0.0)
        arm_w = w(f"{side}Arm")
        sh_w = w(f"{side}Shoulder")

        # --- 어깨(삼각근) 캡: 어깨 관절 주변, 몸통보다 바깥
        # 아래 경계는 각도에 따라 다르다 — 앞쪽(이두 위)은 짧고, 가쪽은 삼각근 결절까지 길다.
        cap = (np.linalg.norm(rel, axis=1) < 0.14) & (P[:, 0] > S[0] - 0.05) & (P[:, 2] > S[2] - 0.13)
        cap &= (arm_w > 0.35) | (w(f"{side}Shoulder") > 0.35)
        t_cap = 0.155 - 0.045 * np.clip(along_f, 0.0, 1.0)
        cap &= t < t_cap
        out["DELT_ANT"] |= cap & (along_f > 0.42)
        out["DELT_POST"] |= cap & (along_f < -0.42)
        out["DELT_LAT"] |= cap & (np.abs(along_f) <= 0.42)

        # --- 상완(이두/삼두): 삼각근 부착부 **아래**부터 팔꿈치까지
        ua = (t > 0.105) & (t < 0.255) & (r < 0.088) & (arm_w > 0.5)
        out["BICEPS"] |= ua & (along_f > 0.20)
        out["TRICEPS"] |= (t > 0.125) & (t < 0.265) & (r < 0.092) & (arm_w > 0.5) & (along_f < -0.25)

        # --- 전완 굴곡근(상완요골근·원회내근·손목굴곡근): 팔꿈치 바로 아래 ~ 손목
        # 전완 축(팔꿈치→손목)으로 따로 좌표계를 만든다. 앞·가쪽 2/3 가 굴곡근 덩어리다.
        W = H[f"{side}Hand"] * np.array([sx, 1.0, 1.0])
        fa = unit(W - E)
        frel = P - E
        ft = frel @ fa
        frv = frel - np.outer(ft, fa)
        fr = np.linalg.norm(frv, axis=1)
        ffp = unit(fwd - fa * float(fwd @ fa))
        falong = np.where(fr > 1e-9, (frv @ ffp) / np.maximum(fr, 1e-9), 0.0)
        fore_w = w(f"{side}ForeArm")
        hand_w = w(f"{side}Hand")
        flen = float(np.linalg.norm(W - E))
        out["FOREARM_FLEX"] |= (fore_w > 0.5) & (hand_w < 0.35) \
            & (ft > -0.012) & (ft < 0.78 * flen) & (fr < 0.060) & (falong > 0.10)

        # --- 대흉근(가슴): 몸통 앞면, 쇄골(1.435)~늑골
        # 아래 경계는 **가쪽으로 올라가는 사선**이다(흉골 부착부는 6늑연골까지 내려오고,
        # 겨드랑이 쪽은 더 위에서 끝난다) — 사각형으로 칠하면 가슴 아래에 딱딱한 띠가 생긴다.
        z_low = 1.19 + 0.75 * np.maximum(P[:, 0] - 0.02, 0.0)
        chest = (N[:, 1] < -0.30) & (P[:, 1] < -0.02) & (P[:, 0] > 0.012) & (P[:, 0] < 0.168) \
            & (P[:, 2] > z_low) & (P[:, 2] < 1.437)
        chest &= (arm_w < 0.5) & (sh_w < 0.85)
        out["PECS_CLAVICULAR"] |= chest & (P[:, 2] >= 1.352)
        out["PECS_STERNAL"] |= chest & (P[:, 2] < 1.352)

        # --- 전거근: 갈비 옆면, 대흉근 **아래 경계선 아래** ~ 허리 위, 가쪽을 향한 면
        serr = (P[:, 1] < -0.004) & (N[:, 0] > 0.20) & (P[:, 0] > 0.092) & (P[:, 0] < 0.175) \
            & (P[:, 2] < z_low) & (P[:, 2] > 1.105) & (P[:, 2] < 1.325)
        serr &= (arm_w < 0.20) & (sh_w < 0.45)
        out["SERRATUS"] |= serr

        # --- 등 한 판: 견갑대(위) / 광배(아래) 두 층으로 나누고, 견갑대 안을 안→밖 3분할
        #     1.295~1.398 = 견갑대(능형 → 승모 중·하 → 회전근개)
        #     그 아래 = 광배, 단 하부 승모의 내측 삼각형은 승모가 가져간다.
        # 규칙은 shared/upper_back_partition.py (순수 numpy — pytest 가 배타성을 기계 검증한다).
        bp = UBP.partition(P, N, arm_w, rel)
        for _g, _m in bp.items():
            out[_g] |= _m

        # --- 승모(상부): 목덜미 ~ 어깨 위, 뒤·위쪽
        tu = (P[:, 1] > -0.02) & (P[:, 2] > 1.398) & (P[:, 2] < 1.525) & (P[:, 0] > 0.028) \
            & (P[:, 0] < 0.125)
        tu &= (arm_w < 0.4)
        out["TRAPS_UPPER"] |= tu

        # --- 중둔근: 골반 가쪽(대둔근 위), 옆면
        gm = (P[:, 2] > 0.925) & (P[:, 2] < 1.075) & (P[:, 0] > 0.088) & (P[:, 0] < 0.178) \
            & (N[:, 0] > 0.05) & (P[:, 1] > -0.07)
        out["GLUTE_MED"] |= gm

    # 승모 중·하부는 좌우를 한 그룹으로 쓰지만 정중선 양쪽을 모두 덮어야 한다 → 위 루프가 덮는다.
    return out


def feather(mask, e0, e1, iters=2, self_w=0.5, lo=0.30, hi=0.80):
    """이진 마스크 → 경계가 부드러운 가중치(0~1). 근육 테두리가 사각형으로 보이지 않게 된다.

    메시 변 위에서 이웃 평균 2회 → 경계 1~2 cm 가 0.3~0.8 로 훼이드된다.
    """
    f = mask.astype(float)
    n = len(f)
    for _ in range(iters):
        acc = np.zeros(n)
        cnt = np.zeros(n)
        np.add.at(acc, e0, f[e1])
        np.add.at(acc, e1, f[e0])
        np.add.at(cnt, e0, 1.0)
        np.add.at(cnt, e1, 1.0)
        nz = cnt > 0
        f[nz] = self_w * f[nz] + (1.0 - self_w) * acc[nz] / cnt[nz]
    return np.clip((f - lo) / (hi - lo), 0.0, 1.0)


def crossfade(weights, names):
    """이웃 그룹의 페더 가중치를 **합 1** 로 정규화한다(겹침 띠 제거).

    각 마스크는 자기 경계 밖으로 1~2 cm 번지므로, 맞닿은 두 그룹을 같이 켜면 그 띠에서
    두 번 칠해진다. 합이 1 을 넘는 정점만 나눠서 경계가 한 번만 그려지게 한다.
    """
    total = np.zeros_like(next(iter(weights.values())))
    for n in names:
        total = total + weights[n]
    over = total > 1.0
    if over.any():
        for n in names:
            weights[n][over] = weights[n][over] / total[over]
    return int(over.sum())


def extend_core(mesh, co, nr, e0, e1):
    """CORE 를 아래(복직근 하부·하복부)로 늘린다 — 플랭크에서 복부가 점등되도록.

    기존 CORE 는 z 1.15~1.51 의 **앞 몸통**이라 늑골·흉부까지 덮는다(fc05 의 '늑골 벌어짐'
    신호로 쓰여 일부러 그렇게 두었다). 아래 경계가 배꼽 위에서 끊기면 06 플랭크의 코어
    발광이 가슴에만 앉아 보인다. 그래서 **합집합**으로만 늘린다(fc05 화면은 그대로).
    """
    idx = {g.name: g.index for g in mesh.vertex_groups}
    gi = idx["CORE"]
    cur = np.zeros(len(co))
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group == gi:
                cur[v.index] = g.weight
                break
    ext = (nr[:, 1] < -0.15) & (co[:, 1] < -0.01) & (np.abs(co[:, 0]) < 0.135) \
        & (co[:, 2] > 1.015) & (co[:, 2] < 1.16)
    new = np.maximum(cur, feather(ext, e0, e1))
    vg = mesh.vertex_groups["CORE"]
    changed = np.where(np.abs(new - cur) > 0.01)[0]
    for lo, hi, val in ((0.35, 0.5, 0.45), (0.5, 0.7, 0.6), (0.7, 0.85, 0.75), (0.85, 10.0, 0.9)):
        sel = [int(i) for i in changed if lo <= new[i] < hi]
        if sel:
            vg.add(sel, val, "REPLACE")
    print("CORE_EXT n=%d (was %d lit)" % (int(ext.sum()), int((cur > 0.35).sum())))


def overlap_audit(weights):
    """그룹 쌍별 '같이 켜지는 정점' 수 — 분할이 실제로 겹치지 않는지 증명한다."""
    bad = {}
    names = [g for g in GROUPS if g in weights]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = int(((weights[a] > 0.5) & (weights[b] > 0.5)).sum())
            if both:
                bad["%s+%s" % (a, b)] = both
    return bad


def apply_to(blend_path, check=False, plot=None):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    mesh = bpy.data.objects["char1"]
    me = mesh.data
    co = np.array([tuple(mesh.matrix_world @ v.co) for v in me.vertices], float)
    nr = np.array([tuple(v.normal) for v in me.vertices], float)
    H = {b.name: np.array(tuple(arm.matrix_world @ b.head_local), float) for b in arm.data.bones}

    cache = {}

    def gw(name):
        if name not in cache:
            gi = mesh.vertex_groups[name].index if name in mesh.vertex_groups else -1
            arr = np.zeros(len(me.vertices))
            if gi >= 0:
                for v in me.vertices:
                    for g in v.groups:
                        if g.group == gi:
                            arr[v.index] = g.weight
                            break
            cache[name] = arr
        return cache[name]

    masks = build_masks(co, nr, H, gw)
    e0 = np.array([e.vertices[0] for e in me.edges])
    e1 = np.array([e.vertices[1] for e in me.edges])
    weights = {g: feather(m, e0, e1) for g, m in masks.items()}
    # 등 분할 4종은 **경계를 넘나드는** 페더를 써야 한다 — 안쪽으로만 훼이드하면 맞닿은 두
    # 그룹을 같이 켰을 때 경계 정점의 가중치가 threshold(0.35) 근처로 떨어져 어두운 이음선이 된다.
    # 바깥으로 번지게 두고 합을 1 로 정규화하면 경계는 양쪽 0.5 씩으로 이어진다.
    for g in BACK_SET:
        weights[g] = feather(masks[g], e0, e1, lo=0.06, hi=0.75)
    faded = crossfade(weights, BACK_SET)
    print("CROSSFADE %d verts (back partition)" % faded)
    report = {}
    for g, m in masks.items():
        ids = np.where(m)[0]
        a = co[ids] if len(ids) else np.zeros((0, 3))
        wv = weights[g]
        report[g] = dict(n=int(len(ids)),
                         n_lit=int((wv > 0.35).sum()),
                         x=[round(float(a[:, 0].min()), 3), round(float(a[:, 0].max()), 3)] if len(ids) else None,
                         y=[round(float(a[:, 1].min()), 3), round(float(a[:, 1].max()), 3)] if len(ids) else None,
                         z=[round(float(a[:, 2].min()), 3), round(float(a[:, 2].max()), 3)] if len(ids) else None,
                         x_med=round(float(np.median(np.abs(a[:, 0]))), 3) if len(ids) else None)
        if not check:
            vg = mesh.vertex_groups.get(g) or mesh.vertex_groups.new(name=g)
            for lo, hi, val in ((0.35, 0.5, 0.45), (0.5, 0.7, 0.6), (0.7, 0.85, 0.75), (0.85, 10.0, 0.9)):
                sel = np.where((wv >= lo) & (wv < hi))[0]
                if len(sel):
                    vg.add(sel.tolist(), val, "REPLACE")
    print("MUSCLES " + json.dumps(report, ensure_ascii=False))
    audit = overlap_audit(weights)
    print("OVERLAP " + json.dumps(audit, ensure_ascii=False))
    if plot:
        os.makedirs(plot, exist_ok=True)
        np.savez(os.path.join(plot, "masks_%s.npz" % os.path.basename(blend_path).replace(".blend", "")),
                 co=co, nr=nr, **{g: masks[g] for g in GROUPS})
    if not check:
        extend_core(mesh, co, nr, e0, e1)
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print("SAVED", blend_path)
    return report


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    check = "--check" in argv
    plot = argv[argv.index("--plot") + 1] if "--plot" in argv else None
    for b in BLENDS:
        apply_to(b, check=check, plot=plot)
