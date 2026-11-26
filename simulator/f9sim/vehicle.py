"""Vehicle geometry, mass properties and propellant slosh parameters.

Body axes: x along the vehicle axis from the nozzle exit plane (x = 0; the
heat shield is at geometry.x_base) toward the nose; y, z lateral. All
stations are in metres from the nozzle exit plane.

Mass properties are built from components: dry structure items at their
stations, two propellant tanks (RP-1 below, LOX above) draining at the engine
mixture ratio, and the upper stack while attached. Liquid in each tank is a
column whose height follows its mass, so the centre of mass migrates as it
does on the real stage. Everything is tabulated once against stage-1
propellant mass and interpolated in O(1) inside the integrator.

Slosh: first lateral mode of each tank as an equivalent spring-mass (Abramson,
NASA SP-106; Dodge, SwRI 2000) for an upright cylindrical tank with depth h
and radius R, xi = 1.841:

    m1 / m_liq = 2 tanh(xi h/R) / (xi (xi^2 - 1) h/R)
    w1^2       = (a_axial xi / R) tanh(xi h/R)
    h1         = h - (2R/xi) tanh(xi h/2R)     (height above the liquid bottom)
"""
import math

import numpy as np

from .params import P

XI1 = 1.841


class Geometry:
    """Stations and dimensions of the stage and stack."""

    def __init__(self):
        g = lambda k: P("geometry." + k)
        self.d = g("diameter")
        self.r = 0.5 * self.d
        self.r_tank = self.r - g("tank_wall_offset")
        self.d_fairing = g("diameter_fairing")
        # tank lengths follow from the propellant load, the densities and the
        # ullage; the LOX tank sits on the RP-1 tank across a common dome
        mp, mr = P("mass.prop_stage1"), P("mass.mixture_ratio")
        area = math.pi * self.r_tank ** 2
        k = 1.0 + g("ullage_frac")
        l_lox = k * mp * mr / (1.0 + mr) / P("mass.rho_lox") / area
        l_rp1 = k * mp / (1.0 + mr) / P("mass.rho_rp1") / area
        x0 = g("x_rp1_bottom")
        self.x_rp1 = (x0, x0 + l_rp1)
        self.x_lox = (x0 + l_rp1, x0 + l_rp1 + l_lox)
        self.x_base = g("x_base")
        self.x_s1_top = g("x_stage1_top")
        self.x_booster_top = g("x_interstage_top")
        self.x_s2_top = g("x_stage2_top")
        self.len_total = g("length_total")
        self.fairing = (g("fairing_boattail_len"), g("fairing_barrel_len"),
                        g("fairing_ogive_len"))
        self.x_gimbal = g("x_gimbal")
        self.x_nozzle_exit = g("x_nozzle_exit")
        self.r_engines = g("engine_ring_radius")
        self.x_fin = g("x_gridfin")
        self.x_imu = g("x_imu")

    def profile(self, config):
        """Outer mould line as (x, radius) pairs from the base up.

        config: "stack" (fairing on top), "booster" (stage 1 with interstage,
        open at the top)."""
        r = self.r
        pts = [(self.x_base, r)]
        if config == "booster":
            pts.append((self.x_booster_top, r))
            return pts
        bt, br, og = self.fairing
        rf = 0.5 * self.d_fairing
        x0 = self.len_total - bt - br - og
        pts += [(x0, r), (x0 + bt, rf), (x0 + bt + br, rf)]
        # tangent ogive nose
        rho = (rf * rf + og * og) / (2.0 * rf)
        for k in range(1, 21):
            s = og * k / 20.0
            y = math.sqrt(max(rho * rho - s * s, 0.0)) + rf - rho
            pts.append((x0 + bt + br + s, max(y, 0.0)))
        return pts


class Component:
    __slots__ = ("name", "mass", "x0", "length", "radius", "shell")

    def __init__(self, name, mass, x0, length, radius, shell):
        self.name, self.mass, self.x0 = name, mass, x0
        self.length, self.radius, self.shell = length, radius, shell

    @property
    def xcg(self):
        return self.x0 + 0.5 * self.length

    def inertia(self):
        """(I_roll, I_pitch) about the component's own centre of mass."""
        m, r, L = self.mass, self.radius, self.length
        if self.shell:
            return m * r * r, m * (6.0 * r * r + L * L) / 12.0
        return 0.5 * m * r * r, m * (3.0 * r * r + L * L) / 12.0


def slosh_parameters(m_liq, h, R):
    """First-mode spring-mass analogue of a flat-bottomed cylindrical tank.

    Returns (m1, h1, k1_per_accel): slosh mass, its height above the liquid
    bottom, and the spring constant per unit axial acceleration. The fixed
    mass m0 = m_liq - m1 sits where the liquid centre of mass is preserved.
    """
    if m_liq <= 1.0 or h <= 0.02 * R:
        return 0.0, 0.0, 0.0
    hr = h / R
    x = XI1 * hr
    th = math.tanh(x)
    m1 = m_liq * 2.0 * th / (XI1 * (XI1 * XI1 - 1.0) * hr)
    m1 = min(m1, 0.95 * m_liq)
    # Dodge (2000) table 3.2: the pendulum hinge sits at
    #   H = h - (R/xi) [tanh(xi h/2R) - 1/sinh(xi h/R)]   above the bottom
    # (the line of action of the mode's wall and bottom pressure) and the
    # pendulum length is L = R / (xi tanh(xi h/R)); the spring-mass analogue
    # carries its mass at the pendulum-mass height H - L, the axial inertia
    # term m1 f_x s in the vehicle moment making up the difference.
    h1 = h - (2.0 * R / XI1) * math.tanh(0.5 * x)
    return m1, h1, m1 * XI1 / R * th


class MassModel:
    """Mass, CG and inertia vs main propellant and remaining RCS nitrogen.

    m_dry is the legacy reference mass, including the ledger's initial gas
    reserve in avionics_rcs. lookup() subtracts expelled gas at that component's
    station and with its distributed geometry, then shifts the inertia to CG.
    """

    N_TABLE = 401

    def __init__(self, geom=None, payload=None, upper="fairing"):
        self.geom = geom or Geometry()
        g = self.geom
        m = lambda k: P("mass." + k)
        self.m_prop_full = m("prop_stage1")
        self.mr = m("mixture_ratio")
        self.rho_lox = m("rho_lox")
        self.rho_rp1 = m("rho_rp1")
        self.residual = m("residual_frac") * self.m_prop_full
        self.payload = m("payload_ref") if payload is None else float(payload)
        self.upper = upper

        self.dry = self._dry_components()
        self.m_dry = sum(c.mass for c in self.dry)
        self.m_gas_initial = P("propulsion.rcs_gas_initial")
        gas_comp = next(c for c in self.dry if c.name == "avionics_rcs")
        if not 0.0 <= self.m_gas_initial < gas_comp.mass:
            raise ValueError("RCS reserve must fit within mass.avionics_rcs")
        self.gas_x = gas_comp.xcg
        self.gas_ir, self.gas_ip = (i / gas_comp.mass for i in gas_comp.inertia())
        self.upper_comps = self._upper_components()
        self.m_upper = sum(c.mass for c in self.upper_comps)
        self._build_tables()

    # -- components -----------------------------------------------------------
    def _dry_components(self):
        g, m = self.geom, lambda k: P("mass." + k)
        r = g.r
        comps = [
            Component("engines", 9 * m("engine_each"), g.x_nozzle_exit,
                      g.x_gimbal + 0.6 - g.x_nozzle_exit, g.r_engines + 0.45, False),
            Component("thrust_structure", m("thrust_structure"), g.x_base,
                      g.x_rp1[0] - g.x_base, r, False),
            Component("legs", m("legs_total"), m("legs_x0"), m("legs_len"), r + 0.3, True),
            Component("gridfins", m("gridfins_total"), g.x_fin - 0.7, 1.4, r + 1.2, True),
            Component("interstage", m("interstage"), g.x_s1_top,
                      g.x_booster_top - g.x_s1_top, r, True),
            Component("avionics_rcs", m("avionics_rcs"), g.x_s1_top - 1.0, 1.0, r, True),
            Component("pressurant", m("pressurant"), g.x_lox[0], g.x_lox[1] - g.x_lox[0],
                      0.5 * r, False),
        ]
        # tank walls and domes from wall thickness and alloy density
        t = P("structures.skin_thickness")
        rho_s = P("structures.density_struct")
        for name, (x0, x1) in (("rp1_tank", g.x_rp1), ("lox_tank", g.x_lox)):
            shell = 2.0 * math.pi * r * (x1 - x0) * t * rho_s
            domes = 2.0 * (2.0 * math.pi * r * r * 0.7) * t * rho_s * 1.5
            comps.append(Component(name, shell + domes, x0, x1 - x0, r, True))
        # whatever the itemised list does not explain is spread over the
        # stage as secondary structure (raceway, skirts, plumbing, harness)
        target = m("dry_stage1")
        rest = target - sum(c.mass for c in comps)
        if rest < 0.0:
            raise ValueError("itemised dry mass exceeds mass.dry_stage1 by %.0f kg" % -rest)
        comps.append(Component("secondary", rest, g.x_base, g.x_s1_top - g.x_base, r, True))
        return comps

    def _upper_components(self):
        g, m = self.geom, lambda k: P("mass." + k)
        x0 = g.x_booster_top
        s2_len = g.x_s2_top - x0
        comps = [Component("stage2_dry", m("dry_stage2"), x0, s2_len, g.r, True),
                 Component("stage2_prop", m("prop_stage2"), x0 + 0.5, s2_len - 1.0,
                           g.r_tank, False),
                 Component("mvac", m("mvac"), g.x_s1_top + 0.5, x0 - g.x_s1_top, 0.8, False)]
        top = g.len_total - g.x_s2_top
        rf = 0.5 * g.d_fairing
        if self.upper == "fairing":
            comps += [Component("fairing", m("fairing"), g.x_s2_top, top, rf, True),
                      Component("payload", self.payload, g.x_s2_top + 1.5, 0.45 * top,
                                0.6 * rf, False)]
        else:
            comps += [Component("payload", self.payload, g.x_s2_top, 0.6 * top, g.r, False)]
        return comps

    # -- propellant -----------------------------------------------------------
    def split(self, m_prop):
        """(LOX, RP-1) masses for a stage-1 propellant load."""
        m_lox = m_prop * self.mr / (1.0 + self.mr)
        return m_lox, m_prop - m_lox

    def liquid_columns(self, m_prop):
        """[(name, mass, bottom station, height)] for both tanks."""
        g = self.geom
        area = math.pi * g.r_tank ** 2
        m_lox, m_rp1 = self.split(m_prop)
        return [("lox", m_lox, g.x_lox[0], m_lox / (self.rho_lox * area)),
                ("rp1", m_rp1, g.x_rp1[0], m_rp1 / (self.rho_rp1 * area))]

    def tank_capacity(self):
        """Propellant the tank volumes hold at the ledger densities [kg]."""
        g = self.geom
        area = math.pi * g.r_tank ** 2
        return {"lox": self.rho_lox * area * (g.x_lox[1] - g.x_lox[0]),
                "rp1": self.rho_rp1 * area * (g.x_rp1[1] - g.x_rp1[0])}

    # -- properties ----------------------------------------------------------
    def properties(self, m_prop, stacked, slosh=False):
        """Exact (uncached) properties: mass, x_cg, I_roll, I_pitch, and the
        slosh list [(m1, x_station, k_per_accel)] if slosh is True (then the
        slosh masses are excluded from the rigid mass and inertia)."""
        comps = list(self.dry)
        if stacked:
            comps += self.upper_comps
        sl = []
        for name, ml, x0, h in self.liquid_columns(m_prop):
            if ml <= 0.0:
                continue
            if slosh:
                m1, h1, k1 = slosh_parameters(ml, h, self.geom.r_tank)
                m0 = ml - m1
                x0c = x0 + (ml * 0.5 * h - m1 * h1) / max(m0, 1e-9)
                comps.append(Component(name, m0, x0c - 0.5 * h, h, self.geom.r_tank, False))
                sl.append((m1, x0 + h1, k1))
            else:
                comps.append(Component(name, ml, x0, h, self.geom.r_tank, False))
        mass = sum(c.mass for c in comps) + sum(s[0] for s in sl)
        rigid = sum(c.mass for c in comps)
        # one reference point for everything: the centre of mass of the whole
        # system with the slosh masses at rest (the state's position is that
        # point); the rigid part's inertia is taken about it
        xcg = (sum(c.mass * c.xcg for c in comps) + sum(m1 * x1 for m1, x1, _ in sl)) / mass
        i_roll = i_pitch = 0.0
        for c in comps:
            ir, ip = c.inertia()
            # liquid does not spin with the tank: no roll inertia
            if c.name not in ("lox", "rp1"):
                i_roll += ir
            i_pitch += ip + c.mass * (c.xcg - xcg) ** 2
        return mass, rigid, xcg, i_roll, i_pitch, sl

    def _build_tables(self):
        self.mp_grid = np.linspace(0.0, self.m_prop_full, self.N_TABLE)
        self._dm = float(self.mp_grid[1] - self.mp_grid[0])
        self.tables = {}
        for stacked in (True, False):
            for slosh in (False, True):
                rows = []
                for mp in self.mp_grid:
                    mass, rigid, xcg, ir, ip, sl = self.properties(mp, stacked, slosh)
                    row = [mass, rigid, xcg, ir, ip]
                    for k in range(2):
                        row += list(sl[k]) if k < len(sl) else [0.0, 0.0, 0.0]
                    rows.append(row)
                self.tables[(stacked, slosh)] = np.array(rows).T.tolist()

    def lookup(self, m_prop, stacked, slosh=False, m_gas=None):
        """Interpolated row: [mass, rigid mass, x_cg, I_roll, I_pitch,
        m1_lox, x1_lox, k1_lox, m1_rp1, x1_rp1, k1_rp1]."""
        s = m_prop / self._dm
        i = int(s)
        if i < 0:
            i, f = 0, 0.0
        elif i >= self.N_TABLE - 1:
            i, f = self.N_TABLE - 2, 1.0
        else:
            f = s - i
        tab = self.tables[(stacked, slosh)]
        row = [col[i] + f * (col[i + 1] - col[i]) for col in tab]
        gas = self.m_gas_initial if m_gas is None else m_gas
        removed = self.m_gas_initial - gas
        if removed == 0.0:
            return row
        mass, rigid, cg, ir, ip = row[:5]
        new_cg = (mass * cg - removed * self.gas_x) / (mass - removed)
        shift = cg - new_cg
        # Slosh masses are absent from rigid inertia, whose first mass
        # moment about the total-system CG therefore need not vanish.
        first_moment = sum(row[j] * (cg - row[j + 1]) for j in (5, 8))
        row[:5] = [mass - removed, rigid - removed, new_cg,
                   ir - removed * self.gas_ir,
                   ip + 2.0 * shift * first_moment + rigid * shift * shift
                   - removed * (self.gas_ip + (self.gas_x - new_cg) ** 2)]
        return row

    def xcg_rates(self, m_prop, stacked, mdot, slosh=False, m_gas=None, gas_flow=0.0):
        """Rate of the centre-of-mass station as the propellant drains
        (mdot > 0), and a zero second element (the step change of the rate at
        an engine event is applied by the simulator)."""
        s = m_prop / self._dm
        # the slope of the interval lookup() interpolates in, so the rate is
        # the derivative of the interpolated position (a central difference
        # here made the truth's IMU velocity disagree with its position)
        i = min(max(int(s), 0), self.N_TABLE - 2)
        x = self.tables[(stacked, slosh)][2]
        slope = (x[i + 1] - x[i]) / self._dm
        if (m_gas is None or m_gas == self.m_gas_initial) and gas_flow == 0.0:
            return -slope * mdot, 0.0
        row = self.lookup(m_prop, stacked, slosh, m_gas)
        base_mass = row[0] + (self.m_gas_initial - m_gas if m_gas is not None else 0.0)
        base_cg = x[i] + (m_prop / self._dm - i) * (x[i + 1] - x[i])
        main_slope = (base_mass * slope + base_cg - row[2]) / row[0]
        gas_slope = (self.gas_x - row[2]) / row[0]
        return -main_slope * mdot - gas_slope * gas_flow, 0.0

    def inertia_rate(self, m_prop, stacked, mdot, slosh=False, m_gas=None, gas_flow=0.0):
        """d(I_roll, I_pitch)/dt from the table slope."""
        if mdot == 0.0 and gas_flow == 0.0:
            return 0.0, 0.0
        s = m_prop / self._dm
        i = min(max(int(s), 0), self.N_TABLE - 2)
        tab = self.tables[(stacked, slosh)]
        k = -mdot / self._dm
        if (m_gas is not None and m_gas != self.m_gas_initial) or gas_flow > 0.0:
            gas = self.m_gas_initial if m_gas is None else m_gas
            eps = 1e-3
            lo, hi = max(0.0, m_prop - eps), min(self.m_prop_full, m_prop + eps)
            a, b = self.lookup(lo, stacked, slosh, gas), self.lookup(hi, stacked, slosh, gas)
            gl, gh = max(0.0, gas - eps), gas + eps
            c, d = self.lookup(m_prop, stacked, slosh, gl), self.lookup(m_prop, stacked, slosh, gh)
            return tuple(-mdot * (b[j] - a[j]) / (hi - lo)
                         - gas_flow * (d[j] - c[j]) / (gh - gl) for j in (3, 4))
        return k * (tab[3][i + 1] - tab[3][i]), k * (tab[4][i + 1] - tab[4][i])
