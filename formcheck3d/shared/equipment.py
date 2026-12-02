"""equipment — 공용 **기구(장비)** 규격·배치·실측. **Blender 불필요**.

`HUMAN_POSE_ARCHITECTURE.md` §3.7 의 `prop` 를 03~14 공통으로 쓴다.

지금까지 바벨은 렌더 스크립트마다 좌표를 손으로 적었다. 그래서
  · 바가 바닥에 닿았는지(플레이트 하단 z=0)를 아무도 계산하지 않았고,
  · 정강이와 바 사이 거리를 눈으로 맞췄고,
  · 손은 바 위에 '대충' 놓았다(허공 그립).
이 모듈은 그 셋을 **수치**로 만든다. 규격은 실제 IPF/IWF 치수다.

    import equipment as EQ
    bar = EQ.Barbell(plates=[20, 20], kind="olympic")     # 20kg 바 + 좌우 20kg = 60kg
    bar.place(y_m=0.03)                                   # 바닥 접지(z=0) 위에 놓는다
    bar.axis_z_m, bar.total_mass_kg, bar.grips(480)       # 0.225, 60.0, [(-0.24,..),(+0.24,..)]
    gap = EQ.shin_bar_gap(pos, bar, side="Left")          # 정강이-바 수평 거리(mm)
    load = bar.load()                                     # com_validator.total_com(load=...) 용

규격 출처
  · 올림픽 바벨: 길이 2200 mm, 샤프트 지름 28 mm, 슬리브 지름 50 mm, 슬리브 길이 415 mm,
    그립 매끈 구역(중앙) 1310 mm 사이, 링(파워) 810 mm 간격 — IWF Technical Rules.
  · 데드리프트 바: 길이 2400 mm, 샤프트 27 mm (IPF 규격).
  · 플레이트: 지름 450 mm(25·20·15·10 kg 범퍼/우레탄), 이하는 400·325·225·190·160 mm.
  · 플레이트가 450 mm 이면 바 축은 바닥에서 **225 mm** — 데드리프트 셋업의 기준 높이다.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------- 규격표
BARBELL_SPECS = {
    "olympic": dict(mass_kg=20.0, total_len_mm=2200.0, shaft_dia_mm=28.0, sleeve_dia_mm=50.0,
                    sleeve_len_mm=415.0, inner_span_mm=1310.0, ring_mm=810.0),
    "deadlift": dict(mass_kg=20.0, total_len_mm=2400.0, shaft_dia_mm=27.0, sleeve_dia_mm=50.0,
                     sleeve_len_mm=415.0, inner_span_mm=1310.0, ring_mm=810.0),
    "women": dict(mass_kg=15.0, total_len_mm=2010.0, shaft_dia_mm=25.0, sleeve_dia_mm=50.0,
                  sleeve_len_mm=320.0, inner_span_mm=1310.0, ring_mm=810.0),
}

# 지름(mm), 두께(mm), 질량(kg) — 한쪽에 끼우는 한 장
PLATE_SPECS = {
    25.0: dict(dia_mm=450.0, thick_mm=65.0, mass_kg=25.0),
    20.0: dict(dia_mm=450.0, thick_mm=55.0, mass_kg=20.0),
    15.0: dict(dia_mm=450.0, thick_mm=40.0, mass_kg=15.0),
    10.0: dict(dia_mm=325.0, thick_mm=32.0, mass_kg=10.0),
    5.0: dict(dia_mm=225.0, thick_mm=25.0, mass_kg=5.0),
    2.5: dict(dia_mm=190.0, thick_mm=22.0, mass_kg=2.5),
    1.25: dict(dia_mm=160.0, thick_mm=18.0, mass_kg=1.25),
}

# 벤치·풀업바 — 04·05·12·14 의 '환경'이 되는 기구
# 높이 450 mm = 표준 플랫 벤치(니 폴리테이얼 높이와 같아 발바닥이 바닥에 닿는 기준).
BENCH_SPECS = {
    "flat_standard": dict(height_mm=450.0, pad_len_mm=1200.0, pad_width_mm=300.0,
                          pad_thick_mm=70.0, seat_gap_mm=0.0, frame_w_mm=140.0,
                          leg_inset_mm=380.0, foot_len_mm=540.0),
    "adjustable_30": dict(height_mm=450.0, pad_len_mm=1200.0, pad_width_mm=300.0,
                          pad_thick_mm=70.0, seat_gap_mm=120.0, frame_w_mm=140.0,
                          leg_inset_mm=380.0, foot_len_mm=540.0),
}
# 랙 — 04(벤치프레스) · 12(힙쓰러스트) 공용. 업라이트 내경은 바 슬리브·플레이트가 지나갈 폭.
RACK_SPECS = {
    "bench_press": dict(inner_w_mm=1100.0, post_mm=60.0, height_mm=1150.0, hook_z_mm=900.0,
                        base_len_mm=1300.0, base_w_mm=1100.0, hook_depth_mm=90.0),
    "squat": dict(inner_w_mm=1250.0, post_mm=75.0, height_mm=1500.0, hook_z_mm=1050.0,
                  base_len_mm=1400.0, base_w_mm=1250.0, hook_depth_mm=90.0),
}
PULLUP_SPECS = {
    "standard": dict(dia_mm=32.0, height_mm=2400.0, width_mm=1200.0, depth_mm=0.0),
    "doorway": dict(dia_mm=28.0, height_mm=2000.0, width_mm=700.0, depth_mm=0.0),
}

X = (1.0, 0.0, 0.0)     # 바 축 = 캐릭터 좌우 (com_validator 좌표계와 동일)


class Equipment:
    """기구 공통 껍데기 — 배치(y, x)·바닥 접지(z=0) 규약만 담는다."""

    kind = "generic"

    def __init__(self, **params):
        self.p = dict(params)
        self.pos = (0.0, 0.0, 0.0)

    def place(self, y_m=0.0, x_m=0.0, z_m=None):
        self.pos = (float(x_m), float(y_m), float(self.contact_z_m() if z_m is None else z_m))
        return self.pos

    def contact_z_m(self):
        return 0.0

    def describe(self):
        return "%s %s" % (self.kind, {k: v for k, v in self.p.items()})


class Barbell(Equipment):
    """바벨 — 샤프트(그립 구역)·슬리브·플레이트 스택.

    접지 규약: **플레이트 하단이 z=0** 이면 축은 (가장 큰 플레이트 반지름) 만큼 떠 있다.
    450 mm 플레이트 → 축 z = 225 mm. 이 값이 데드리프트 셋업의 '바 높이'다.
    """

    kind = "barbell"

    def __init__(self, kind="olympic", plates=None, mass_kg=None, extra_plate_mass_kg=0.0):
        spec = dict(BARBELL_SPECS[kind])
        if mass_kg is not None:
            spec["mass_kg"] = float(mass_kg)
        super().__init__(**spec)
        self.p["kind_name"] = kind
        self.plates = sorted([float(p) for p in (plates or [])], reverse=True)
        self.p["plates"] = list(self.plates)
        self.p["extra_plate_mass_kg"] = float(extra_plate_mass_kg)

    # ------------------------------------------------------------ 질량·높이
    @property
    def total_mass_kg(self):
        return float(self.p["mass_kg"]) + 2.0 * (sum(self.plates) + float(self.p["extra_plate_mass_kg"]))

    @property
    def bar_mass_kg(self):
        return float(self.p["mass_kg"])

    @property
    def plate_mass_kg(self):
        return 2.0 * (sum(self.plates) + float(self.p["extra_plate_mass_kg"]))

    @property
    def shaft_radius_m(self):
        return float(self.p["shaft_dia_mm"]) / 2000.0

    @property
    def max_plate_dia_mm(self):
        return max([PLATE_SPECS[p]["dia_mm"] for p in self.plates] or [0.0])

    def axis_z_m(self):
        """바닥에 플레이트로 서 있을 때의 **축 높이**(m). 플레이트가 없으면 낮은 랙(0.11)."""
        if not self.plates and not self.p["extra_plate_mass_kg"]:
            return 0.11
        return max(0.11, self.max_plate_dia_mm / 2000.0)

    def hold(self, axis_z_m, y_m=None):
        """축 높이를 **직접** 준다 — 바가 손에 들려 공중에 있는 자세(벤치프레스·프레스).

        `place()` 는 '플레이트가 바닥에 닿은' 배치라 축이 225 mm 로 고정된다.
        들고 있는 바는 그 규약이 아니므로 축 높이를 입력으로 받는다.
        """
        z = float(axis_z_m) - self.axis_z_m()
        self.pos = (self.pos[0], float(self.pos[1] if y_m is None else y_m), z)
        return dict(point=(self.pos[0], self.pos[1], float(axis_z_m)), direction=X)

    def contact_z_m(self):
        return 0.0

    def plate_bottom_z_m(self):
        return self.pos[2] + self.axis_z_m() - self.max_plate_dia_mm / 2000.0

    # ------------------------------------------------------------ 배치·축
    def axis(self):
        """바 축: 한 점(중앙)과 단위 방향."""
        return dict(point=(self.pos[0], self.pos[1], self.pos[2] + self.axis_z_m()),
                    direction=X, radius_m=self.shaft_radius_m,
                    length_m=float(self.p["total_len_mm"]) / 1000.0)

    def axis_point(self, x_m=0.0):
        a = self.axis()
        return (a["point"][0] + x_m, a["point"][1], a["point"][2])

    def grips(self, width_mm=480.0, sides=("Left", "Right")):
        """그립 중심(손이 바를 쥐는 축 위의 점) — 폭은 **양손 간격**.

        x 부호는 com_validator 규약(+X = 캐릭터 왼쪽)과 같다.
        """
        half = float(width_mm) / 2000.0
        sign = {"Left": 1.0, "Right": -1.0}
        return {s: self.axis_point(sign[s] * half) for s in sides}

    def smooth_zone_mm(self):
        """중앙 매끈(그립) 구역 길이 — 그립 폭이 이 안에 있어야 손이 너클에 걸리지 않는다."""
        return float(self.p["inner_span_mm"])

    def sleeve_positions(self):
        """좌우 슬리브 시작 x(m) 와 각 플레이트의 x 구간."""
        inner = float(self.p["inner_span_mm"]) / 2000.0
        out = {"Left": [], "Right": []}
        for s, sg in (("Left", 1.0), ("Right", -1.0)):
            x = inner
            for p in self.plates:
                t = PLATE_SPECS[p]["thick_mm"] / 1000.0
                out[s].append(dict(mass_kg=p, dia_mm=PLATE_SPECS[p]["dia_mm"],
                                   x_mm=[round(sg * x * 1000, 1), round(sg * (x + t) * 1000, 1)],
                                   x_center=sg * (x + t / 2)))
                x += t
        return out

    # ------------------------------------------------------------ CoM·부하
    def load(self):
        """`com_validator.total_com(load=...)` 에 바로 넣는 외부 하중.

        바 질량은 **축 중앙**, 플레이트 질량은 **각 슬리브 중심**에 둔다(좌우 대칭이면 x=0 으로 합쳐진다).
        회전(요) 이 없는 정지 자세에서는 둘 다 같은 x 이므로 합성해도 결과가 같다.
        """
        a = self.axis()
        out = [dict(id="bar_shaft", mass_kg=self.bar_mass_kg, pos=list(a["point"]))]
        if self.plate_mass_kg > 0:
            out.append(dict(id="bar_plates", mass_kg=self.plate_mass_kg, pos=list(a["point"])))
        return out

    def load_at(self, x_m=None):
        """중량을 **한 점**으로 볼 때의 하중(그립 정렬·CoM 계산용)."""
        pt = self.axis_point(0.0 if x_m is None else x_m)
        return [dict(id="barbell", mass_kg=self.total_mass_kg, pos=list(pt))]

    # ------------------------------------------------------------ 렌더용 프리미티브
    def mesh_primitives(self):
        """Blender 없이도 만들 수 있는 **기구 형상 서술**(원기둥 목록). render 측이 이걸로 만든다.

        kind="cylinder": 중심(center)·축(axis)·반지름·길이.
        """
        a = self.axis()
        cx, cy, cz = a["point"]
        prims = [dict(kind="cylinder", name="shaft", center=[cx, cy, cz], axis=list(X),
                      radius_m=self.shaft_radius_m,
                      length_m=float(self.p["inner_span_mm"]) / 1000.0 + 0.02,
                      material="steel")]
        # 슬리브
        inner = float(self.p["inner_span_mm"]) / 2000.0
        sl = float(self.p["sleeve_len_mm"]) / 1000.0
        for s, sg in (("Left", 1.0), ("Right", -1.0)):
            prims.append(dict(kind="cylinder", name=f"sleeve_{s}",
                              center=[cx + sg * (inner + sl / 2), cy, cz], axis=list(X),
                              radius_m=float(self.p["sleeve_dia_mm"]) / 2000.0,
                              length_m=sl, material="steel"))
        for s, stack in self.sleeve_positions().items():
            for i, pl in enumerate(stack):
                # ★ 두께는 **절대값** — 오른쪽 슬리브의 x 구간이 음수 방향이라 그냥 빼면
                #   length_m 이 음수가 되고, 원기둥이 뒤집혀 법선이 안쪽을 향한다
                #   (04 v1: 오른쪽 원판이 순검정으로 나온 진짜 원인 — 조명 문제가 아니었다).
                prims.append(dict(kind="cylinder", name=f"plate_{s}_{i}",
                                  center=[cx + pl["x_center"], cy, cz], axis=list(X),
                                  radius_m=pl["dia_mm"] / 2000.0,
                                  length_m=abs(pl["x_mm"][1] - pl["x_mm"][0]) / 1000.0,
                                  material="plate"))
        return prims


class Bench(Equipment):
    """플랫 벤치 — 패드 상면(z=height)이 5점 접지의 기준면이다.

    y 규약: `place(y_m=…)` 는 **패드 중점**. 머리 쪽이 +Y, 발 쪽이 −Y 이다(캐릭터와 같은 축).
    패드는 1200 mm 라, 머리끝을 패드 헤드 쪽 끝에 두면 골반 접지점은 꼬리 끝에서 약 400 mm
    (허벅지 위)에 온다 — 실제 플랫 벤치에서 사람이 눕는 자리와 같다.
    """

    kind = "bench"

    def __init__(self, kind="flat_standard", **kw):
        spec = dict(BENCH_SPECS[kind])
        spec.update(kw)
        super().__init__(**spec)
        self.p["kind_name"] = kind

    @property
    def top_z_m(self):
        return self.p["height_mm"] / 1000.0

    @property
    def pad_len_m(self):
        return self.p["pad_len_mm"] / 1000.0

    @property
    def pad_width_m(self):
        return self.p["pad_width_mm"] / 1000.0

    def pad_span_y(self):
        """패드 앞뒤 구간 [꼬리(−Y), 헤드(+Y)] (m)."""
        half = self.pad_len_m / 2.0
        return [self.pos[1] - half, self.pos[1] + half]

    def pad_surface(self, y_m=None):
        """패드 윗면: 5점 접지(머리·견갑·둔부)가 놓이는 평면."""
        y = self.pos[1] if y_m is None else float(y_m)
        half = self.pad_len_m / 2.0
        return dict(z_m=self.top_z_m, y_span_m=[y - half, y + half],
                    width_m=self.pad_width_m)

    def contact_plane(self):
        """접지 기준면 — 법선 +Z, 높이 z=450 mm, 패드 구간."""
        sp = self.pad_span_y()
        return dict(z_m=self.top_z_m, normal=(0.0, 0.0, 1.0), y_span_m=sp,
                    x_span_m=[self.pos[0] - self.pad_width_m / 2, self.pos[0] + self.pad_width_m / 2])

    def mesh_primitives(self):
        """렌더용 형상 — 패드 + 프레임(종빔·다리·바닥 받침). Blender 가 박스로 만든다.

        옆에서 봐도 '벤치'로 읽히게: 패드 아래 종빔 1개, 양끝 다리 2쌍, 각 다리 밑 가로 받침.
        """
        y0 = self.pos[1]
        L, W, T = self.pad_len_m, self.pad_width_m, self.p["pad_thick_mm"] / 1000.0
        top = self.top_z_m
        fw = self.p["frame_w_mm"] / 1000.0
        inset = self.p["leg_inset_mm"] / 1000.0
        foot_len = self.p["foot_len_mm"] / 1000.0
        leg_h = top - T
        prims = [dict(kind="box", name="pad", center=[self.pos[0], y0, top - T / 2],
                      size=[W, L, T], material="pad")]
        prims.append(dict(kind="box", name="beam", center=[self.pos[0], y0, top - T - 0.045],
                          size=[fw, L * 0.80, 0.09], material="steel"))
        for i, yy in enumerate((y0 - inset, y0 + inset)):
            for sx in (-1.0, 1.0):
                prims.append(dict(kind="box", name="leg_%d%s" % (i, "L" if sx > 0 else "R"),
                                  center=[sx * fw * 0.42, yy, leg_h / 2],
                                  size=[0.075, 0.075, leg_h], material="steel"))
            prims.append(dict(kind="box", name="foot_%d" % i, center=[0.0, yy, 0.028],
                              size=[foot_len, 0.08, 0.056], material="steel"))
        return prims


class Rack(Equipment):
    """파워 랙 — 업라이트 2본 + 바닥 받침 + J-hook. `place(y_m=…)` 는 업라이트의 y.

    J-hook 높이는 `hook_z_mm`(기본 900) — 벤치프레스에서 바를 걸어 두는 높이다.
    """

    kind = "rack"

    def __init__(self, kind="bench_press", **kw):
        spec = dict(RACK_SPECS[kind])
        spec.update(kw)
        super().__init__(**spec)
        self.p["kind_name"] = kind

    @property
    def inner_half_m(self):
        return self.p["inner_w_mm"] / 2000.0

    def hooks(self):
        """J-hook(바가 걸리는 점) — 좌우."""
        z = self.p["hook_z_mm"] / 1000.0
        return {"Left": (self.pos[0] + self.inner_half_m, self.pos[1], z),
                "Right": (self.pos[0] - self.inner_half_m, self.pos[1], z)}

    def bar_rest(self):
        """빈 바가 랙에 걸렸을 때의 축(점 + 방향)."""
        z = self.p["hook_z_mm"] / 1000.0
        return dict(point=(self.pos[0], self.pos[1], z), direction=X, z_m=z)

    def mesh_primitives(self):
        y0 = self.pos[1]
        h = self.p["height_mm"] / 1000.0
        post = self.p["post_mm"] / 1000.0
        bl = self.p["base_len_mm"] / 1000.0
        z_h = self.p["hook_z_mm"] / 1000.0
        prims = []
        for sg, nm in ((1.0, "L"), (-1.0, "R")):
            x = sg * self.inner_half_m
            prims.append(dict(kind="box", name="post_" + nm, center=[x, y0, h / 2],
                              size=[post, post, h], material="steel"))
            prims.append(dict(kind="box", name="base_" + nm, center=[x, y0, 0.035],
                              size=[post * 1.4, bl, 0.07], material="steel"))
            # J-hook: 업라이트 앞(몸 쪽, −Y)으로 튀어나온 받침 + 위로 세운 걸림
            prims.append(dict(kind="box", name="hook_" + nm,
                              center=[x, y0 - self.p["hook_depth_mm"] / 2000.0, z_h - 0.015],
                              size=[post * 1.2, self.p["hook_depth_mm"] / 1000.0, 0.03],
                              material="steel"))
            prims.append(dict(kind="box", name="hook_up_" + nm,
                              center=[x, y0 - self.p["hook_depth_mm"] / 1000.0, z_h + 0.05],
                              size=[post * 1.2, 0.025, 0.11], material="steel"))
        prims.append(dict(kind="box", name="cross", center=[0.0, y0, h - post / 2],
                          size=[self.inner_half_m * 2 + post, post * 0.8, post], material="steel"))
        return prims


class BenchPressStation:
    """플랫 벤치 + 랙 + 바 — 04(벤치프레스)·12(힙쓰러스트)가 함께 쓰는 **배치**.

    좌표 약속(캐릭터·com_validator 와 같다): +X 왼쪽, +Y 뒤(=머리 쪽), +Z 위.
      · 패드 상면 z = 450 mm, 패드 중점 y = `bench_y`
      · 랙 업라이트는 패드 헤드 쪽 끝 + `rack_back_m`(기본 0.10 m)
      · 바는 `bar_over_chest(y_m, z_m)` 로 '든 바'의 축을 직접 지정한다(공중).
    """

    def __init__(self, bench=None, rack=None, bar=None, bench_y=0.0, rack_back_m=0.10):
        self.bench = bench or Bench()
        self.bench.place(y_m=float(bench_y))
        self.rack = rack or Rack()
        head_end = self.bench.pad_span_y()[1]
        self.rack.place(y_m=head_end + float(rack_back_m))
        self.bar = bar or Barbell(plates=[20.0])

    # ------------------------------------------------------------ 기준값
    @property
    def pad_z_m(self):
        return self.bench.top_z_m

    @property
    def pad_span_y(self):
        return self.bench.pad_span_y()

    def bar_over_chest(self, y_m, z_m):
        """든 바의 축을 (y, z) 로 놓는다 — 플레이트는 공중(바닥 접지 규약 아님)."""
        self.bar.pos = (0.0, float(y_m), 0.0)
        return self.bar.hold(z_m, y_m=y_m)

    def grips(self, width_mm=480.0):
        return self.bar.grips(width_mm)

    def five_point_zone(self):
        """패드 위 5점 접지 구간(머리·상배부·둔근)이 들어와야 하는 y 범위."""
        return dict(y_span_m=list(self.pad_span_y()), z_m=self.pad_z_m,
                    width_m=self.bench.pad_width_m)

    def mesh_primitives(self):
        return self.bench.mesh_primitives() + self.rack.mesh_primitives()

    def describe(self):
        sp = self.pad_span_y
        return ("bench %.0f mm · pad %.0f×%.0f mm · y[%.0f,%.0f] mm · rack hook %.0f mm · bar %.1f kg"
                % (self.pad_z_m * 1000, self.bench.pad_len_m * 1000, self.bench.pad_width_m * 1000,
                   sp[0] * 1000, sp[1] * 1000, self.rack.p["hook_z_mm"], self.bar.total_mass_kg))


class PullupBar(Equipment):
    kind = "pullup_bar"

    def __init__(self, kind="standard", **kw):
        spec = dict(PULLUP_SPECS[kind])
        spec.update(kw)
        super().__init__(**spec)
        self.pos = (0.0, 0.0, self.p["height_mm"] / 1000.0)

    def axis(self):
        return dict(point=(self.pos[0], self.pos[1], self.pos[2]), direction=X,
                    radius_m=self.p["dia_mm"] / 2000.0, length_m=self.p["width_mm"] / 1000.0)

    def grips(self, width_mm=480.0, sides=("Left", "Right")):
        half = float(width_mm) / 2000.0
        sign = {"Left": 1.0, "Right": -1.0}
        return {s: (sign[s] * half + self.pos[0], self.pos[1], self.pos[2]) for s in sides}

    def mesh_primitives(self):
        return [dict(kind="cylinder", name="pullup_bar", center=list(self.pos), axis=list(X),
                     radius_m=self.p["dia_mm"] / 2000.0, length_m=self.p["width_mm"] / 1000.0,
                     material="steel")]


# ---------------------------------------------------------------- spec → 기구
def from_spec(entry):
    """pose_spec v2 의 `external_load[]` 한 항목 → 기구 객체.

    {"kind":"barbell", "variant":"olympic", "plates_kg":[20,20], "mass_kg":20}
    {"kind":"bench",   "variant":"flat_standard"}
    {"kind":"pullup_bar", "variant":"standard"}
    """
    k = (entry or {}).get("kind", "barbell")
    if k == "barbell":
        return Barbell(kind=entry.get("variant", "olympic"),
                       plates=entry.get("plates_kg") or [],
                       mass_kg=entry.get("bar_mass_kg"),
                       extra_plate_mass_kg=float(entry.get("extra_plate_mass_kg", 0.0)))
    if k == "bench":
        return Bench(kind=entry.get("variant", "flat_standard"))
    if k in ("pullup_bar", "pullup"):
        return PullupBar(kind=entry.get("variant", "standard"))
    raise ValueError("unknown equipment kind: %r" % (k,))


# ---------------------------------------------------------------- 실측
def shin_bar_gap(pos, bar, side="Left", shin_radius_m=0.035):
    """정강이 **앞면**과 바 축의 수평 거리(mm). 양수 = 바가 정강이 앞.

    정강이는 무릎·발목 관절을 잇는 선이고, 그 앞면은 반지름(shin_radius) 만큼 앞이다.
    바 높이(축 z)에서 그 선의 y 를 보간해 잰다 — 눈으로 맞추던 값을 수치로 만든다.
    """
    knee = pos[f"{side}Leg"]
    ankle = pos[f"{side}Foot"]
    z_bar = bar.axis()["point"][2]
    z0, z1 = float(ankle[2]), float(knee[2])
    t = 0.0 if abs(z1 - z0) < 1e-9 else (z_bar - z0) / (z1 - z0)
    y_shin = float(ankle[1]) + t * (float(knee[1]) - float(ankle[1]))
    y_bar = float(bar.axis()["point"][1])
    # +Y = 뒤. 바가 정강이보다 앞(-Y)이면 y_bar < y_shin - r
    return (y_shin - shin_radius_m - y_bar) * 1000.0


def plate_floor_gap_mm(bar):
    """플레이트 하단과 바닥의 간격(mm). 0 이면 접지."""
    return (bar.plate_bottom_z_m()) * 1000.0


def bar_over_midfoot_mm(pos, bar, side="Left"):
    """바 축이 **중족부(mid-foot)** 에서 앞(+)/뒤(-) 로 벗어난 거리(mm).

    중족부 = 발목과 발끝의 중간(발 길이의 중점). 바가 여기 위에 있어야 한다.
    """
    ankle = pos[f"{side}Foot"]
    toe = pos[f"{side}ToeBase"]
    y_mid = 0.5 * (float(ankle[1]) + float(toe[1]))
    return (y_mid - float(bar.axis()["point"][1])) * 1000.0


def describe(bar):
    a = bar.axis()
    return ("%s %.1fkg (바 %.1f + 플레이트 %.1f)  축 z %.0fmm (지름 %s)  그립 매끈 %.0fmm"
            % (bar.p.get("kind_name", "barbell"), bar.total_mass_kg, bar.bar_mass_kg,
               bar.plate_mass_kg, a["point"][2] * 1000.0,
               "/".join("%g" % p for p in bar.plates) or "없음", bar.smooth_zone_mm()))


if __name__ == "__main__":
    b = Barbell(plates=[20, 20])
    print(describe(b))
    print("axis", b.axis())
    print("grips(480)", {k: tuple(round(x, 3) for x in v) for k, v in b.grips(480).items()})
    print("plates", b.sleeve_positions())
    print("load", b.load())
    print("floor gap %.2f mm" % plate_floor_gap_mm(b))
    bench = Bench()
    print("bench top", bench.top_z_m, bench.pad_surface(y_m=0.4))
    pb = PullupBar()
    print("pullup", pb.axis())
