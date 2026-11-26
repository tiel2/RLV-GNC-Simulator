"""Structural dynamics and loads.

Bending
    The vehicle is a free-free Euler-Bernoulli beam: two-node Hermite elements
    with consistent mass, line mass from the mass model (structure, engines,
    liquid columns, upper stack) and bending stiffness EI = E pi r^3 t of the
    tank shell. The generalised eigenproblem K phi = w^2 M phi is solved at a
    set of propellant loads; the two zero-frequency rigid modes are dropped
    and the first bending modes are normalised to unit generalised mass. The
    simulator carries the first mode in each lateral plane.

Loads
    Given a flight state, the distributed aerodynamic load (strip theory, the
    same model the aerodynamic database is built from), the thrust at the
    gimbal plane and the d'Alembert inertia load are integrated from the top
    down into axial force N(x), shear V(x) and bending moment M(x). The shell
    check combines them into an equivalent axial load P_eq = N + 2|M|/r and
    compares the resulting stress, relieved by tank pressure, with yield and
    with the knocked-down buckling stress of a pressurised cylinder.

Landing legs
    Four legs end in footpads on a ring; each strut carries a crushable core
    that transmits at most F_crush while it strokes. Footpad contact with the
    deck is a stiff penalty spring with friction.
"""
import bisect
import math

import numpy as np
from scipy.linalg import eigh

from .params import P
from .vehicle import Component


# ---------------------------------------------------------------------------
# beam model
# ---------------------------------------------------------------------------
class Beam:
    def __init__(self, mass_model, stacked, n_el=80):
        g = mass_model.geom
        self.mm = mass_model
        self.stacked = stacked
        self.x0 = g.x_nozzle_exit
        self.x1 = g.len_total if stacked else g.x_booster_top
        self.nodes = np.linspace(self.x0, self.x1, n_el + 1)
        self.E = P("structures.youngs_modulus") * 1e9
        t = P("structures.skin_thickness")
        r = g.r
        self.EI = np.full(n_el, self.E * math.pi * r ** 3 * t)
        xm = 0.5 * (self.nodes[1:] + self.nodes[:-1])
        # engine section and interstage are stiffer / softer than tank barrels
        self.EI[xm < g.x_rp1[0]] *= P("structures.ei_factor_engine_section")
        self.EI[(xm > g.x_s1_top) & (xm < g.x_booster_top)] *= P("structures.ei_factor_interstage")
        if stacked:
            self.EI[xm > g.x_s2_top] *= P("structures.ei_factor_fairing")

    def line_mass(self, m_prop):
        """Mass per element [kg] from the component list."""
        comps = list(self.mm.dry)
        if self.stacked:
            comps += self.mm.upper_comps
        for name, ml, x0, h in self.mm.liquid_columns(m_prop):
            if ml > 0:
                comps.append(Component(name, ml, x0, h, self.mm.geom.r_tank, False))
        edges = self.nodes
        me = np.zeros(len(edges) - 1)
        for c in comps:
            a, b = c.x0, c.x0 + max(c.length, 1e-6)
            lo = np.clip(edges[:-1], a, b)
            hi = np.clip(edges[1:], a, b)
            me += c.mass * (hi - lo) / (b - a)
        # an empty element (above a payload with no fairing) would make the
        # mass matrix singular; give it the skin's mass
        return np.maximum(me, 20.0 * np.diff(edges))

    def modes(self, m_prop, n_modes=2):
        """Bending frequencies [rad/s] and mode shapes (w, slope) at the nodes,
        normalised to unit generalised mass."""
        x = self.nodes
        n = len(x)
        K = np.zeros((2 * n, 2 * n))
        M = np.zeros((2 * n, 2 * n))
        me = self.line_mass(m_prop)
        for e in range(n - 1):
            L = x[e + 1] - x[e]
            EI = self.EI[e]
            k = EI / L ** 3 * np.array([[12, 6 * L, -12, 6 * L],
                                        [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                        [-12, -6 * L, 12, -6 * L],
                                        [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
            mu = me[e] / L
            m = mu * L / 420.0 * np.array([[156, 22 * L, 54, -13 * L],
                                           [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                           [54, 13 * L, 156, -22 * L],
                                           [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
            idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
            K[np.ix_(idx, idx)] += k
            M[np.ix_(idx, idx)] += m
        w2, v = eigh(K, M)
        keep = range(2, 2 + n_modes)          # the first two are the rigid modes
        omega = np.sqrt(w2[list(keep)])
        shapes = []
        for j in keep:
            phi = v[:, j]
            gm = phi @ M @ phi
            phi = phi / math.sqrt(gm)
            shapes.append((phi[0::2], phi[1::2]))
        return omega, shapes

    def at(self, shape, xq):
        """Interpolate a mode's displacement and slope at station xq."""
        w, s = shape
        return float(np.interp(xq, self.nodes, w)), float(np.interp(xq, self.nodes, s))


class FlexTable:
    """First-mode frequency and modal values vs main propellant.

    Modal shapes retain the reference RCS gas loading; gas depletion updates
    the rigid mass properties separately in MassModel.lookup().
    """

    def __init__(self, mass_model, stacked):
        from .aerodynamics import BodyAero
        g = mass_model.geom
        beam = Beam(mass_model, stacked)
        body = BodyAero(g, "stack" if stacked else "booster")
        # denser below 15 % propellant, where the booster lands and its mode
        # changes fastest with the last propellant
        frac = np.concatenate([np.linspace(0.0, 0.15, 13), np.linspace(0.15, 1.0, 18)[1:]])
        self.mp = frac * mass_model.m_prop_full
        rows = []
        for mp in self.mp:
            om, shapes = beam.modes(mp, 1)
            sh = shapes[0]
            # sign convention: positive displacement at the top of the vehicle
            if sh[0][-1] < 0:
                sh = (-sh[0], -sh[1])
            pg, sg = beam.at(sh, g.x_gimbal)
            pi_, si = beam.at(sh, g.x_imu)
            pf, _ = beam.at(sh, g.x_fin)
            pr, sr = beam.at(sh, P("geometry.x_radar"))
            # modal weights of the distributed aerodynamic load: the mode
            # shape at each strip of the body times the strip's growth of
            # area (potential lift; growing and shrinking area separately,
            # for the nose-first and the engine-first flow) and its
            # planform (crossflow drag), so that the generalised force is
            # q sum phi_i dCN_i S_ref without the strips at run time
            ph = np.interp(body.xm, beam.nodes, sh[0])
            w = []
            for dS_flow in (-body.dS, body.dS):            # nose first, engine first
                w += [float(np.sum(ph * np.where(dS_flow > 0, dS_flow, 0.0))),
                      float(np.sum(ph * np.where(dS_flow < 0, dS_flow, 0.0)))]
            w.append(float(np.sum(ph * 2.0 * body.rm * body.dx)))
            rows.append([om[0], pg, sg, pi_, si, pf, pr, sr] + w)
        self.cols = np.array(rows).T.tolist()
        self._mp = self.mp.tolist()
        self.n = len(self._mp)

    def lookup(self, m_prop):
        """[omega, phi_gimbal, slope_gimbal, phi_imu, slope_imu, phi_fin,
        phi_radar, slope_radar, then the five aerodynamic modal weights:
        potential (growing, shrinking area) nose first, the same engine
        first, crossflow planform]."""
        mp = self._mp
        i = min(max(bisect.bisect_right(mp, m_prop) - 1, 0), self.n - 2)
        f = min(max((m_prop - mp[i]) / (mp[i + 1] - mp[i]), 0.0), 1.0)
        return [c[i] + f * (c[i + 1] - c[i]) for c in self.cols]


# ---------------------------------------------------------------------------
# flight loads
# ---------------------------------------------------------------------------
def flight_loads(beam, m_prop, aero_lines, thrust_b, x_cg, f_b, wdot_b, w_b):
    """Axial force, shear and bending moment along the vehicle.

    aero_lines: (fx, fn) aerodynamic force per element [N] along x and in the
                load plane (from Aerodynamics.distributed);
    thrust_b:   thrust vector in body axes at the gimbal plane [N];
    f_b:        specific force at the centre of mass [m/s^2];
    wdot_b, w_b: angular acceleration and rate [rad/s^2, rad/s].
    Returns x (element centres), N (compression positive), V, M (in the plane
    of the resultant lateral load)."""
    me = beam.line_mass(m_prop)
    x = 0.5 * (beam.nodes[1:] + beam.nodes[:-1])
    fx_a, fn_a = aero_lines
    r = x - x_cg
    # lateral specific force of each station in the load plane: rigid
    # translation plus angular acceleration (centripetal terms are second order)
    a_lat = f_b[2] - wdot_b[1] * r
    a_ax = f_b[0] - (w_b[1] ** 2 + w_b[2] ** 2) * r
    # d'Alembert: element load = external - m a
    q_lat = fn_a - me * a_lat
    q_ax = fx_a - me * a_ax
    g = beam.mm.geom
    i_g = int(np.searchsorted(x, g.x_gimbal))
    q_lat = q_lat.copy()
    q_ax = q_ax.copy()
    q_lat[i_g] += thrust_b[2]
    q_ax[i_g] += thrust_b[0]
    # integrate from the free top end down
    V = np.cumsum(q_lat[::-1])[::-1]
    N = -np.cumsum(q_ax[::-1])[::-1]
    dx = np.diff(beam.nodes)
    M = np.cumsum((V * dx)[::-1])[::-1]
    return x, N, V, M


def shell_margins(x, N, M, geom, p_tank=None):
    """Stress-based margins of safety along the shell (compression critical)."""
    E = P("structures.youngs_modulus") * 1e9
    t = P("structures.skin_thickness")
    sy = P("structures.sigma_yield") * 1e6
    fos = P("structures.fos")
    p = P("structures.tank_pressure") * 1e6 if p_tank is None else p_tank
    r = geom.r
    in_tank = ((x >= geom.x_rp1[0]) & (x <= geom.x_lox[1])).astype(float)
    p_eq = N + 2.0 * np.abs(M) / r
    sigma = p_eq / (2.0 * math.pi * r * t) - in_tank * p * r / (2.0 * t)
    # NASA SP-8007: knock-down factor for axial compression, plus the
    # pressure-stabilisation increment (curve fit to SP-8007 fig. 6)
    phi = math.sqrt(r / t) / 16.0
    gamma = 1.0 - 0.901 * (1.0 - math.exp(-phi))
    pbar = p / E * (r / t) ** 2
    dgamma = 0.4 * (1.0 - math.exp(-3.0 * pbar))
    s_cr = (gamma + in_tank * dgamma) * 0.605 * E * t / r
    allow = np.minimum(sy, s_cr) / fos
    with np.errstate(divide="ignore", invalid="ignore"):
        ms = np.where(sigma > 0, allow / sigma - 1.0, np.inf)
    return sigma, allow, ms


# ---------------------------------------------------------------------------
# landing legs
# ---------------------------------------------------------------------------
class Legs:
    def __init__(self, geom):
        self.n = int(P("legs.count"))
        self.r_pad = P("legs.pad_radius")
        self.x_pad = P("legs.pad_station")
        self.F_crush = P("legs.crush_force")
        self.stroke_max = P("legs.crush_stroke")
        self.k_ground = P("legs.ground_stiffness")
        self.c_ground = P("legs.ground_damping")
        self.mu = P("legs.friction")
        ph0 = math.radians(P("legs.phase"))
        self.phi = [ph0 + k * 2.0 * math.pi / self.n for k in range(self.n)]
        self.stroke = [0.0] * self.n
        self.peak = [0.0] * self.n
        self.deployed = False

    def pads_body(self):
        """Footpad positions in body axes, shortened by each leg's stroke.
        The strut runs from the pad up and in toward the hinge; its stroke
        raises the pad along the vehicle axis to first order."""
        return [(self.x_pad + s, self.r_pad * math.cos(p), self.r_pad * math.sin(p))
                for s, p in zip(self.stroke, self.phi)]

    def contact(self, pads_up, pads_vel_up, pads_vel_tan, dt):
        """Ground reaction for each pad.

        pads_up: pad height above the deck [m]; pads_vel_up: its rate;
        pads_vel_tan: tangential velocity (2-vector in the deck plane).
        Returns list of (normal force, (tangential force 2-vector))."""
        out = []
        for i in range(self.n):
            d = -pads_up[i]
            if d <= 0.0 or not self.deployed:
                out.append((0.0, (0.0, 0.0)))
                continue
            Nf = max(self.k_ground * d - self.c_ground * pads_vel_up[i], 0.0)
            if Nf > self.F_crush and self.stroke[i] < self.stroke_max:
                # the core crushes at the plateau load: the strut shortens at
                # the pad's sink rate instead of the deck pushing harder
                Nf = self.F_crush
                if pads_vel_up[i] < 0.0:
                    self.stroke[i] = min(self.stroke_max, self.stroke[i] - pads_vel_up[i] * dt)
            self.peak[i] = max(self.peak[i], Nf)
            vt = pads_vel_tan[i]
            sp = math.hypot(vt[0], vt[1])
            k = -self.mu * Nf / max(sp, 0.05) if sp > 0 else 0.0
            out.append((Nf, (k * vt[0], k * vt[1])))
        return out
