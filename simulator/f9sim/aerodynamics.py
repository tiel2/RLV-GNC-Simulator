"""Aerodynamic model: database build-up and runtime evaluation.

Body (axisymmetric, any incidence 0-180 deg)
    Normal force by Jorgensen's method (NASA TR R-474) applied strip-wise:

        dCN = [ K_M dS/dxi sin(2a) cos(a/2)  +  eta Cdn(M sin a) 2r sin^2 a ] dxi / S_ref

    xi runs from the end that meets the flow (nose when a < 90 deg, base when
    a > 90 deg) and a is measured from that end's axis. The first term is the
    slender-body (potential) lift of area that grows downstream; area that
    shrinks downstream (a boat-tail) carries negative lift, reduced by an
    efficiency factor because the lee-side flow separates. A flat leading face
    -- the booster's engine end, or the open interstage -- carries no
    potential lift. The second term is the viscous crossflow drag of the
    cylinder in the crossflow plane. The centre of pressure follows from the
    distribution, so it moves with Mach and incidence without being fitted.

    Axial force:  CA(a) = CA0 cos^2 a (a <= 90),  -CA180 cos^2 a (a > 90)
        CA0   nose-first: fairing nose + boat-tail pressure drag (TP1 Euler
              CFD where available, transonic/subsonic correlation below it)
              + base drag of the engine end;
        CA180 base-first: blunt engine face (Rayleigh pitot pressure times a
              face factor, checked against TP1 CFD) + base drag of the open
              interstage;
        friction: compressible turbulent flat plate at the actual Reynolds
              number, evaluated at run time.

    Rate damping: the strip model linearised in each strip's local crossflow
    velocity w(x) = V sin a + q (x - x_cg); the three moments I0, I1, I2 of
    the linearised strip load are tabulated so the damping force and moment
    about any centre of mass follow exactly at run time.

Grid fins
    Each fin separately: local velocity including rotation, incidence on the
    fin plane after deflection, normal force and drag from the cascade table
    (TP1 Euler solves above Mach 1.2) or the subsonic/transonic model.

Plume
    Retro-propulsion shields the face: pressure drag times f(C_T). On ascent
    the plumes fill the base: base drag times a power-on factor.

Reference area: the core cross-section (pi d^2 / 4) for every configuration.
Reference length for moments: the core diameter.
"""
import bisect
import json
import math
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

from .params import DATA, P

GAMMA = 1.4
MACH_GRID = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15,
             1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0,
             6.0, 7.0, 8.0, 10.0]
ALPHA_STEP = 2.5
ALPHA_GRID = [ALPHA_STEP * k for k in range(int(180 / ALPHA_STEP) + 1)]


def _load_correlations():
    with open(os.path.join(DATA, "aero_correlations.json"), encoding="utf-8") as fh:
        return json.load(fh)


def pitot_cp(mach):
    """Stagnation pressure coefficient behind a normal shock (Rayleigh pitot)."""
    g = GAMMA
    if mach < 1e-6:
        return 1.0
    if mach <= 1.0:
        pr = (1.0 + 0.5 * (g - 1.0) * mach * mach) ** (g / (g - 1.0))
    else:
        m2 = mach * mach
        pr = ((g + 1.0) ** 2 * m2 / (4.0 * g * m2 - 2.0 * (g - 1.0))) ** (g / (g - 1.0)) \
            * (1.0 - g + 2.0 * g * m2) / (g + 1.0)
    return (pr - 1.0) / (0.5 * g * mach * mach)


def skin_friction(mach, re_l):
    """Mean compressible turbulent skin friction: Schoenherr-type incompressible
    value (Prandtl-Schlichting fit) with the Frankl-Voishel/White compressibility
    factor. Within a few percent of van Driest II for adiabatic walls up to
    Mach 5, and cheap enough for the integrator."""
    re_l = max(re_l, 1e5)
    cf_i = 0.455 / math.log10(re_l) ** 2.58
    return cf_i * (1.0 + 0.144 * mach * mach) ** -0.65


class Correlations:
    def __init__(self):
        c = _load_correlations()
        self.raw = c
        t = c["crossflow_drag"]
        self.cdn = PchipInterpolator(t["mc"], t["cdn"], extrapolate=False)
        self.cdn_range = (t["mc"][0], t["mc"][-1], t["cdn"][-1])
        t = c["crossflow_eta"]
        self._eta_ld, self._eta = t["fineness"], t["eta"]
        self._eta_mn, self._eta_gain = t["mn"], t["mach_gain"]
        t = c["base_pressure"]
        self.cpb = PchipInterpolator(t["mach"], t["cpb"], extrapolate=False)
        self.cpb_end = t["cpb"][-1], t["mach"][-1]
        t = c["blunt_face_factor"]
        self.face = PchipInterpolator(t["mach"], t["k"], extrapolate=False)
        self.face_end = t["k"][-1]
        self.gf = c["gridfin_subsonic"]
        t = c["retropropulsion"]
        self._srp_m, self._srp_c = t["mach"], t["ct_scale"]

    def crossflow_cd(self, mc):
        lo, hi, last = self.cdn_range
        return float(self.cdn(min(max(mc, lo), hi))) if mc < hi else last

    def eta(self, fineness, mc):
        """Finite-length factor; the relief fades as the crossflow turns
        transonic and supersonic (TR R-474 fig. 6)."""
        e = float(np.interp(fineness, self._eta_ld, self._eta))
        return min(1.0, e * float(np.interp(mc, self._eta_mn, self._eta_gain)))

    def srp_scale(self, mach):
        return float(np.interp(mach, self._srp_m, self._srp_c))

    def base_cp(self, mach):
        last, m_end = self.cpb_end
        if mach >= m_end:
            return last * (m_end / mach) ** 2
        return float(self.cpb(max(mach, 0.0)))

    def face_factor(self, mach):
        return float(self.face(min(mach, 10.0))) if mach < 10.0 else self.face_end


class BodyAero:
    """Build-time model of one configuration's body."""

    N_STRIP = 240

    def __init__(self, geom, config, corr=None):
        self.geom = geom
        self.config = config
        self.corr = corr or Correlations()
        prof = geom.profile(config)
        xs = np.array([p[0] for p in prof])
        rs = np.array([p[1] for p in prof])
        self.length = xs[-1] - xs[0]
        self.x = np.linspace(xs[0], xs[-1], self.N_STRIP + 1)
        self.r = np.interp(self.x, xs, rs)
        self.xm = 0.5 * (self.x[1:] + self.x[:-1])
        self.rm = 0.5 * (self.r[1:] + self.r[:-1])
        self.dx = np.diff(self.x)
        self.dS = math.pi * np.diff(self.r ** 2)            # area change per strip (+x)
        self.S_ref = math.pi * geom.r ** 2
        self.l_ref = geom.d
        self.fineness = self.length / (2.0 * rs.max())
        self.kappa_bt = P("aerodynamics.boattail_lift_efficiency")
        self.k_nose_sup = P("aerodynamics.nose_cna_supersonic_gain")
        self.swet = float(np.sum(2.0 * math.pi * self.rm * np.sqrt(self.dx ** 2 + np.diff(self.r) ** 2)))
        self.top_open = config == "booster"

    # -- normal force --------------------------------------------------------
    def strip_normal(self, mach, alpha_deg):
        """Normal-force coefficient of each strip (along the crossflow wind)."""
        a = math.radians(alpha_deg)
        nose_first = alpha_deg <= 90.0
        ap = a if nose_first else math.pi - a
        dS_flow = -self.dS if nose_first else self.dS     # growth along the flow
        k_m = 1.0 + self.k_nose_sup * min(max(mach - 1.0, 0.0), 1.0)
        pot = np.where(dS_flow > 0, k_m * dS_flow, self.kappa_bt * dS_flow)
        pot = pot * math.sin(2.0 * ap) * math.cos(0.5 * ap)
        mc = mach * math.sin(a)
        visc = self.corr.eta(self.fineness, mc) * self.corr.crossflow_cd(mc) \
            * 2.0 * self.rm * self.dx * math.sin(a) ** 2
        return (pot + visc) / self.S_ref

    def normal(self, mach, alpha_deg):
        """(CN, Cm about the base / l_ref) -- moment of CN about x = 0."""
        d = self.strip_normal(mach, alpha_deg)
        return float(d.sum()), float((d * self.xm).sum() / self.l_ref)

    def damping(self, mach, alpha_deg):
        """Moments of the strip loads' derivative with respect to the local
        lateral velocity, in and normal to the crossflow plane.

        A body rate changes the lateral velocity of station x by an amount
        proportional to (x - x_cg). At fixed axial velocity a strip's normal
        force N' = q S CN'(alpha) changes, per unit lateral velocity / V,

            in the crossflow plane:  G = 2 sin(a) CN' + cos(a) dCN'/da + M sin(a) dCN'/dM
            normal to it:            G = CN' / sin(a)   (the crossflow turns)

        the first through the dynamic pressure, the incidence
        (d alpha = cos(a) du / V) and the Mach number of the crossflow. Nose-first this is the familiar
        dCN/da; engine-first (a > 90 deg) the incidence measured from the
        leading end falls as the crossflow grows, so cos(a) < 0 and
        dCN'/da < 0 keep the damping sign; at 90 deg it is crossflow drag.
        Returns sum G, sum G x, sum G x^2 for both (x in reference lengths)."""
        da = 0.5
        a0 = min(max(alpha_deg, da), 180.0 - da)
        a = math.radians(a0)
        cn = self.strip_normal(mach, a0)
        g = (self.strip_normal(mach, a0 + da) - self.strip_normal(mach, a0 - da)) \
            / math.radians(2.0 * da)
        dm = 0.01
        gm = (self.strip_normal(mach + dm, a0) - self.strip_normal(max(mach - dm, 0.0), a0)) \
            / (mach + dm - max(mach - dm, 0.0))
        g_par = 2.0 * math.sin(a) * cn + math.cos(a) * g + mach * math.sin(a) * gm
        g_perp = cn / math.sin(a)
        xl = self.xm / self.l_ref
        out = []
        for G in (g_par, g_perp):
            out += [float(G.sum()), float((G * xl).sum()), float((G * xl * xl).sum())]
        return tuple(out)

    # -- axial force ---------------------------------------------------------
    def forebody_pressure(self, mach, nose_first):
        """Pressure drag of the end meeting the flow, on S_ref (no base, no friction)."""
        if nose_first and self.config == "stack":
            return self.corr.raw["stack_forebody"]["scale"] * self._stack_forebody(mach)
        # blunt face: the booster's engine end, or the open interstage when
        # the bare booster flies nose-first
        return self.corr.face_factor(mach) * pitot_cp(mach)

    def _stack_forebody(self, mach):
        t = self.corr.raw["stack_forebody"]
        return float(PchipInterpolator(t["mach"], t["cd"])(min(mach, t["mach"][-1])))

    def base(self, mach, nose_first):
        """Base drag of the trailing end, on S_ref (power off)."""
        if nose_first:
            area = self.S_ref                      # engine end
        elif self.top_open:
            area = self.S_ref                      # open interstage
        else:
            return 0.0                             # pointed nose trailing
        return -self.corr.base_cp(mach) * area / self.S_ref

    def axial_tables(self, mach, alpha_deg):
        a = math.radians(alpha_deg)
        c2 = math.cos(a) ** 2
        if alpha_deg <= 90.0:
            return self.forebody_pressure(mach, True) * c2, self.base(mach, True) * c2
        return -self.forebody_pressure(mach, False) * c2, -self.base(mach, False) * c2

    def build(self):
        """Tables over (Mach, alpha): CA_pressure, CA_base, CN, Cm_base and the
        rate-damping moments in (I) and normal to (J) the crossflow plane."""
        tab = {k: np.zeros((len(MACH_GRID), len(ALPHA_GRID)))
               for k in ("ca_p", "ca_b", "cn", "cmb", "i0", "i1", "i2", "j0", "j1", "j2")}
        for i, m in enumerate(MACH_GRID):
            for j, a in enumerate(ALPHA_GRID):
                tab["ca_p"][i, j], tab["ca_b"][i, j] = self.axial_tables(m, a)
                tab["cn"][i, j], tab["cmb"][i, j] = self.normal(m, a)
                (tab["i0"][i, j], tab["i1"][i, j], tab["i2"][i, j],
                 tab["j0"][i, j], tab["j1"][i, j], tab["j2"][i, j]) = self.damping(m, a)
        return tab

    def distributed(self, mach, alpha_deg, qbar):
        """Normal force per strip [N] (for loads), and strip centres."""
        return self.xm, self.strip_normal(mach, alpha_deg) * qbar * self.S_ref


class GridFinModel:
    """Normal force and drag of one fin vs Mach and incidence (deg)."""

    def __init__(self, corr=None):
        corr = corr or Correlations()
        with open(os.path.join(DATA, "aero_computed.json"), encoding="utf-8") as fh:
            gf = json.load(fh)["gridfin"]
        self.area = P("geometry.gridfin_frontal_area")
        sup = {}
        for r in gf["table"]:
            sup[(r["mach"], r["delta"])] = (r["cn"], r["cd_total"])
        m_sup = sorted({k[0] for k in sup})
        d_sup = sorted({k[1] for k in sup})
        s = corr.gf
        self.deltas = [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 45.0, 60.0, 90.0]
        self.machs = sorted(set(s["mach"]) | set(m_sup))
        cn = np.zeros((len(self.machs), len(self.deltas)))
        cd = np.zeros_like(cn)
        for i, m in enumerate(self.machs):
            for j, d in enumerate(self.deltas):
                cn[i, j], cd[i, j] = self._point(m, d, sup, m_sup, d_sup, s)
        self.cn, self.cd = cn.tolist(), cd.tolist()

    @staticmethod
    def _point(m, d, sup, m_sup, d_sup, s):
        stall = s["stall_deg"]
        dd = min(d, d_sup[-1])
        if m >= m_sup[0]:
            # supersonic: TP1 cascade solves, bilinear in (Mach, delta)
            mm = min(m, m_sup[-1])
            i = max(0, min(len(m_sup) - 2, bisect.bisect_right(m_sup, mm) - 1))
            j = max(0, min(len(d_sup) - 2, bisect.bisect_right(d_sup, dd) - 1))
            tm = (mm - m_sup[i]) / (m_sup[i + 1] - m_sup[i])
            td = (dd - d_sup[j]) / (d_sup[j + 1] - d_sup[j])
            v = [sum(w * sup[(m_sup[a], d_sup[b])][k]
                     for a, b, w in ((i, j, (1 - tm) * (1 - td)), (i + 1, j, tm * (1 - td)),
                                     (i, j + 1, (1 - tm) * td), (i + 1, j + 1, tm * td)))
                 for k in range(2)]
            cn, cdv = v
            slope = sup[(m_sup[i], d_sup[-1])][0] / math.radians(d_sup[-1])
        else:
            slope = float(np.interp(m, s["mach"], s["cna_per_rad"]))
            cd0 = float(np.interp(m, s["mach"], s["cd0"]))
            cn = slope * math.radians(min(d, stall))
            cdv = cd0 + float(np.interp(m, s["mach"], s["cd_induced_k"])) * cn * cn
        if d > dd or (m < m_sup[0] and d > stall):
            # beyond the tabulated / linear range: hold the peak and decay to a
            # broadside value at 90 deg
            peak = cn if d <= stall else slope * math.radians(stall)
            f = min(max((d - max(dd, stall)) / (90.0 - max(dd, stall)), 0.0), 1.0)
            cn = peak * (1.0 - f) + s["cn_broadside"] * f
            cdv = cdv + (s["cd_broadside"] - cdv) * f
        return cn, cdv

    def coeffs(self, mach, inc_deg):
        a = abs(inc_deg)
        ms, ds = self.machs, self.deltas
        m = min(max(mach, ms[0]), ms[-1])
        i = max(0, min(len(ms) - 2, bisect.bisect_right(ms, m) - 1))
        j = max(0, min(len(ds) - 2, bisect.bisect_right(ds, min(a, 90.0)) - 1))
        tm = (m - ms[i]) / (ms[i + 1] - ms[i])
        td = (min(a, 90.0) - ds[j]) / (ds[j + 1] - ds[j])
        cn, cd = self.cn, self.cd
        vn = (cn[i][j] * (1 - tm) + cn[i + 1][j] * tm) * (1 - td) \
            + (cn[i][j + 1] * (1 - tm) + cn[i + 1][j + 1] * tm) * td
        vd = (cd[i][j] * (1 - tm) + cd[i + 1][j] * tm) * (1 - td) \
            + (cd[i][j + 1] * (1 - tm) + cd[i + 1][j + 1] * tm) * td
        return math.copysign(vn, inc_deg), vd


class Aerodynamics:
    """Runtime model: table lookups for the body, per-fin evaluation."""

    CONFIGS = ("stack", "booster")

    def __init__(self, geom, rebuild=False):
        self.geom = geom
        self.corr = Correlations()
        self.bodies = {c: BodyAero(geom, c, self.corr) for c in self.CONFIGS}
        self.tables = {}
        for c, b in self.bodies.items():
            t = b.build()
            self.tables[c] = {k: v.tolist() for k, v in t.items()}
        self.S = math.pi * geom.r ** 2
        self.l = geom.d
        self.fins = GridFinModel(self.corr)
        self.fin_area = self.fins.area
        fr = geom.r + P("geometry.gridfin_root_offset") + 0.5 * P("geometry.gridfin_height")
        ph0 = math.radians(P("geometry.gridfin_phase"))
        self.fin_pos = [(geom.x_fin, fr * math.cos(ph0 + k * math.pi / 2), fr * math.sin(ph0 + k * math.pi / 2))
                        for k in range(4)]
        self.fin_phi = [ph0 + k * math.pi / 2 for k in range(4)]
        self.plume_base_on = P("aerodynamics.power_on_base_factor")
        self.retro_factor = P("aerodynamics.retro_drag_factor")
        self.srp_floor = P("aerodynamics.srp_floor")
        self.mult = {"ca": 1.0, "cn": 1.0, "fin": 1.0, "xcp": 0.0}   # dispersions

    def srp_factor(self, c_t, mach):
        """Fraction of the face pressure drag left under retro-propulsion."""
        return max(self.srp_floor, math.exp(-c_t / self.corr.srp_scale(mach)))

    # -- lookup -----------------------------------------------------------------
    def _bilinear(self, tab, mach, alpha):
        ms = MACH_GRID
        m = min(max(mach, 0.0), ms[-1])
        i = max(0, min(len(ms) - 2, bisect.bisect_right(ms, m) - 1))
        tm = (m - ms[i]) / (ms[i + 1] - ms[i])
        s = alpha / ALPHA_STEP
        j = min(int(s), len(ALPHA_GRID) - 2)
        ta = s - j
        out = {}
        for k, v in tab.items():
            r0, r1 = v[i], v[i + 1]
            out[k] = (r0[j] * (1 - ta) + r0[j + 1] * ta) * (1 - tm) \
                + (r1[j] * (1 - ta) + r1[j + 1] * ta) * tm
        return out

    def body(self, config, u, w, x_cg, rho, a_snd, mu_visc, power_on, retro_ct):
        """Body force and moment about the centre of mass, in body axes.

        u: vehicle velocity relative to the air in body axes; w: body rate."""
        ux, uy, uz = u
        V = math.sqrt(ux * ux + uy * uy + uz * uz)
        if V < 1.0 or rho < 1e-10:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0
        mach = V / a_snd
        q = 0.5 * rho * V * V
        up = math.sqrt(uy * uy + uz * uz)
        alpha = math.degrees(math.atan2(up, ux))
        c = self._bilinear(self.tables[config], mach, alpha)
        # axial: pressure + base (plume-modified) + friction at the real Re
        ca_p = c["ca_p"]
        ca_b = c["ca_b"] * (self.plume_base_on if power_on else 1.0)
        if config == "booster" and alpha > 90.0:
            ca_p *= self.retro_factor
            ca_b *= self.retro_factor
        if retro_ct > 0.0 and alpha > 90.0:
            f = self.srp_factor(retro_ct, mach)
            ca_p *= f
            ca_b *= f
        L = self.bodies[config].length
        cf = skin_friction(mach, rho * V * L / mu_visc)
        ca_f = cf * self.bodies[config].swet / self.S * (ux / V)
        ca = (ca_p + ca_b) * self.mult["ca"] + ca_f
        cn = c["cn"] * self.mult["cn"]
        qS = q * self.S
        Fx = -ca * qS
        # normal force along the crossflow wind, -(0, uy, uz)/up
        if up > 1e-9:
            ey, ez = uy / up, uz / up
        else:
            ey = ez = 0.0
        N = cn * qS
        Fy, Fz = -N * ey, -N * ez
        # moment about the centre of mass: r_cp x F_normal, r_cp = (x_cp - x_cg)
        # with N x_cp = Cm_base q S l
        xcp_moment = c["cmb"] * qS * self.l * self.mult["cn"] + self.mult["xcp"] * self.l * N
        arm_n = xcp_moment - x_cg * N        # = N (x_cp - x_cg)
        # (r,0,0) x (0,Fy,Fz) = (0, -r Fz, r Fy)
        My = arm_n * ez
        Mz = -arm_n * ey
        # rate damping from the linearised strips about x_cg: a rate w moves
        # station x laterally by (x - x_cg) (w_z, -w_y); the strips answer
        # with G_par along the crossflow direction and G_perp normal to it
        xl = x_cg / self.l
        k = qS / V * self.l
        Jm, Jf = [], []
        for a0, a1, a2 in ((c["i0"], c["i1"], c["i2"]), (c["j0"], c["j1"], c["j2"])):
            Jm.append(k * (a2 - 2.0 * xl * a1 + xl * xl * a0) * self.l)   # moment per rate
            Jf.append(k * (a1 - xl * a0))                                # force per rate
        wy_, wz_ = w[2], -w[1]                    # lateral velocity per unit lever
        p = wy_ * ey + wz_ * ez                   # its component along the crossflow
        py, pz = p * ey, p * ez
        Fy -= Jf[0] * py + Jf[1] * (wy_ - py)
        Fz -= Jf[0] * pz + Jf[1] * (wz_ - pz)
        My += Jm[0] * pz + Jm[1] * (wz_ - pz)
        Mz -= Jm[0] * py + Jm[1] * (wy_ - py)
        return (Fx, Fy, Fz), (0.0, My, Mz), mach, q, alpha

    def gridfins(self, u, w, x_cg, rho, a_snd, deflections):
        """Force and moment of the four fins about the centre of mass."""
        Fx = Fy = Fz = Mx = My = Mz = 0.0
        if rho < 1e-10:
            return (0.0,) * 3, (0.0,) * 3
        A = self.fin_area * self.mult["fin"]
        for k in range(4):
            px, py, pz = self.fin_pos[k]
            rx = px - x_cg
            # fin velocity relative to air: u + w x r
            vx = u[0] + w[1] * pz - w[2] * py
            vy = u[1] + w[2] * rx - w[0] * pz
            vz = u[2] + w[0] * py - w[1] * rx
            V = math.sqrt(vx * vx + vy * vy + vz * vz)
            if V < 1.0:
                continue
            ph = self.fin_phi[k]
            d = deflections[k]
            cd_, sd = math.cos(d), math.sin(d)
            # fin normal: tangential direction rotated about the radial axis
            nx, ny, nz = sd, -math.sin(ph) * cd_, math.cos(ph) * cd_
            wx, wy, wz = -vx / V, -vy / V, -vz / V          # wind direction
            s_inc = wx * nx + wy * ny + wz * nz
            inc = math.degrees(math.asin(max(-1.0, min(1.0, s_inc))))
            cn, cdv = self.fins.coeffs(V / a_snd, inc)
            q = 0.5 * rho * V * V * A
            fx = q * (cn * nx + cdv * wx)
            fy = q * (cn * ny + cdv * wy)
            fz = q * (cn * nz + cdv * wz)
            Fx += fx
            Fy += fy
            Fz += fz
            Mx += py * fz - pz * fy
            My += pz * fx - rx * fz
            Mz += rx * fy - py * fx
        return (Fx, Fy, Fz), (Mx, My, Mz)

    def fin_effectiveness(self, mach, qbar, x_cg):
        """Pitch/yaw moment per radian of common fin deflection (linearised)."""
        cn, _ = self.fins.coeffs(mach, 5.0)
        per_rad = cn / math.radians(5.0)
        arm = self.geom.x_fin - x_cg
        # two fins act per axis in a + layout, all four at 1/sqrt(2) in an x layout
        return 2.0 * qbar * self.fin_area * per_rad * arm
