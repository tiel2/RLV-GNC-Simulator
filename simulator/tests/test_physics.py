"""Verification of the models against closed-form results and conservation laws.

    python3 -m unittest discover -s tests

Module 3's five checks come first (no force, gravity only, thrust equal to
weight, zero moment, symmetric thrust); the rest compare each model with an
independent reference.
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from f9sim import earth as E                                     # noqa: E402
from f9sim import frames as F                                    # noqa: E402
from f9sim.aerodynamics import Aerodynamics, BodyAero, pitot_cp, skin_friction  # noqa: E402
from f9sim.atmosphere import Atmosphere, Wind, us76              # noqa: E402
from f9sim.control import Allocator                              # noqa: E402
from f9sim.dynamics import N_STATE, RigidBody                    # noqa: E402
from f9sim.navigation import Navigator                           # noqa: E402
from f9sim.params import P                                       # noqa: E402
from f9sim.propulsion import RCS, Cluster                        # noqa: E402
from f9sim.structures import Beam, FlexTable, Legs               # noqa: E402
from f9sim.vehicle import Geometry, MassModel, slosh_parameters  # noqa: E402


class Vacuum:
    """Atmosphere stand-in with no air."""

    def state(self, z):
        return 0.0, 0.0, 200.0, 300.0


class NoGravity(E.Earth):
    def gravity(self, x, y, z):
        return (0.0, 0.0, 0.0)


class PointMass(E.Earth):
    def __init__(self):
        super().__init__()
        self.j2 = 0.0


# achieved error of each check, its tolerance and the reference, for the
# report's verification table: name -> (value, tolerance, reference)
METRICS = {}


def record(name, value, tol, ref):
    METRICS[name] = (float(value), float(tol), ref)
    return value


def _strips0(aero, cfg, u, x_cg, rho, a):
    """Pitching moment of the strips without rotation."""
    b = aero.bodies[cfg]
    V = math.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
    up = math.hypot(u[1], u[2])
    al = math.degrees(math.atan2(up, u[0]))
    cn = b.strip_normal(V / a, al) * 0.5 * rho * V * V * aero.S
    return float(sum(-(x - x_cg) * (-n * u[2] / up) for x, n in zip(b.xm, cn)))


def build(earth=None, atm=None):
    g = Geometry()
    mm = MassModel(g)
    aero = Aerodynamics(g)
    cl = Cluster(g)
    rcs = RCS(g)
    flex = {True: FlexTable(mm, True), False: FlexTable(mm, False)}
    body = RigidBody(earth or E.Earth(), atm or Vacuum(), Wind(), mm, aero, cl, rcs, flex)
    return body


def state(r, v, q=(1.0, 0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), mp=20000.0):
    x = [0.0] * N_STATE
    x[0:3], x[3:6], x[6:10], x[10:13] = list(r), list(v), list(q), list(w)
    x[13] = mp
    x[26] = P("propulsion.rcs_gas_initial")
    return x


def fly(body, x, t_end, dt=0.02, t=0.0):
    for _ in range(int(round(t_end / dt))):
        x, _ = body.step(t, x, dt)
        t += dt
    return x


R0 = (E.A + 500e3, 0.0, 0.0)


class TestPropellant(unittest.TestCase):
    def setUp(self):
        P.reset_overrides()

    def test_empty_tank_has_no_engine_force_moment_or_flow(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        body.cluster.engines[1].level = 1.0
        body.cluster.engines[1].gimbal = [0.02, -0.03]
        x = state(R0, (10.0, 0.0, 0.0), mp=0.0)
        dx, aux = body.evaluate(0.0, x, True)
        self.assertEqual(aux["thrust"], 0.0)
        self.assertEqual(dx[13], 0.0)
        np.testing.assert_array_equal(aux["F_b"], 0.0)
        np.testing.assert_array_equal(aux["M_b"], 0.0)
        np.testing.assert_array_equal(aux["levels"], 0.0)
        # Main-engine exhaustion leaves the independent RCS available.
        body.rcs.cmd = (100.0, 200.0, -300.0)
        _, aux = body.evaluate(0.0, x, True)
        np.testing.assert_allclose(aux["M_b"], body.rcs.cmd)

    def test_partial_burn_conserves_mass_and_pressure_corrected_impulse(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        cl = body.cluster
        for pressure in (0.0, 101325.0):
            with self.subTest(pressure=pressure):
                body.atm.state = lambda h: (0.0, pressure, 288.15, 340.0)
                for e in cl.engines:
                    e.level = 1.0
                dt = 0.02
                mp = cl.mdot() * dt * 0.1
                expected_impulse = 9 * cl.thrust_each(pressure, 1.0) * dt * 0.1
                x = state(R0, (0.0, 0.0, 0.0), mp=mp)
                end, stages = body.step(0.0, x, dt)
                weights = np.array([1, 2, 2, 1]) * dt / 6.0
                self.assertEqual(end[13], 0.0)
                self.assertAlmostEqual(weights @ [a["mdot"] for a in stages], mp)
                self.assertAlmostEqual(weights @ [a["thrust"] for a in stages], expected_impulse)
                self.assertAlmostEqual(end[3], cl.g0 * cl.isp_vac *
                                       (cl.thrust_each(pressure, 1.0) / cl.T_vac) *
                                       math.log((body.m_dry + mp) / body.m_dry), delta=1e-8)
                coast, stages = body.step(dt, end, dt)
                np.testing.assert_array_equal(coast[3:6], end[3:6])
                self.assertTrue(all(a["thrust"] == 0.0 for a in stages))

    def test_startup_and_shutdown_respect_remaining_fuel(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        cl = body.cluster
        x = state(R0, (0.0, 0.0, 0.0), mp=0.1)
        dt = 0.005
        cl.command("one", 1.0, 0.0)
        consumed = impulse = 0.0
        for k in range(100):
            t = k * dt
            if k == 10:
                cl.command("none", 0.0, t)
            cl.step(dt, t)
            end, stages = body.step(t, x, dt)
            used = dt / 6.0 * sum(w * a["mdot"] for w, a in zip((1, 2, 2, 1), stages))
            self.assertAlmostEqual(x[13] - end[13], used, delta=1e-9)
            consumed += used
            impulse += dt / 6.0 * sum(w * a["thrust"] for w, a in zip((1, 2, 2, 1), stages))
            x = end
        self.assertEqual(x[13], 0.0)
        self.assertAlmostEqual(consumed, 0.1)
        self.assertAlmostEqual(impulse, 0.1 * cl.g0 * cl.isp_vac)

    def test_simulation_logs_cutoff_after_exhaustion(self):
        from f9sim.sim import Config, Simulation
        sim = Simulation("saocom1a", Config(align=False, flex=False, slosh=False,
                                           perfect_nav=True, t_max=0.5, log_rate=100.0))
        sim.x[13] = 0.01
        res = sim.run()
        empty = res.x[:, 13] == 0.0
        self.assertTrue(np.any(empty))
        np.testing.assert_array_equal(res.thrust[empty], 0.0)
        np.testing.assert_array_equal(res.levels[empty], 0.0)
        self.assertGreater(res.t[-1], res.t[np.flatnonzero(empty)[0]])

    def test_shutdown_tail_cannot_burn_more_than_remaining_fuel(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        cl = body.cluster
        cl.engines[1].level = 1.0
        cl.engines[1].gimbal = [0.02, -0.03]
        cl.command("none", 0.0, 0.0)
        dt = 0.02
        cl.step(dt, 0.0)
        x = state(R0, (0.0, 0.0, 0.0), mp=0.01)
        end, stages = body.step(0.0, x, dt)
        self.assertEqual(end[13], 0.0)
        for a in stages:
            cl.set_time(a["t"])
            _, moment, thrust = cl.forces(a["p"], a["xcg"])
            fraction = a["mdot"] / cl.mdot()
            np.testing.assert_allclose(a["M_b"], np.array(moment) * fraction)
            self.assertAlmostEqual(a["thrust"], thrust * fraction)
        np.testing.assert_array_equal(body.evaluate(dt, end, True)[1]["F_b"], 0.0)


class TestModule3(unittest.TestCase):

    def setUp(self):
        P.reset_overrides()

    def test_1_no_force_constant_velocity(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        x0 = state(R0, (100.0, -50.0, 20.0))
        x = fly(body, x0, 60.0)
        record("m3_no_force", np.max(np.abs(np.subtract(x[3:6], x0[3:6]))), 1e-9,
               "velocity unchanged after 60 s [m/s]")
        np.testing.assert_allclose(x[3:6], x0[3:6], atol=1e-9)
        np.testing.assert_allclose(x[0:3], np.add(x0[0:3], np.multiply(60.0, x0[3:6])), atol=1e-6)

    def test_2_gravity_only_conserves_energy_and_momentum(self):
        earth = PointMass()
        body = build(earth=earth)
        body.eff.stacked = False
        x0 = state(R0, (500.0, 7000.0, 300.0))
        x = fly(body, x0, 600.0, dt=0.1)
        en = lambda s: 0.5 * np.dot(s[3:6], s[3:6]) - earth.mu / np.linalg.norm(s[0:3])
        record("m3_gravity_energy", abs(en(x) / en(x0) - 1.0), 5e-10,
               "orbital energy after 600 s, relative")
        self.assertAlmostEqual(en(x) / en(x0), 1.0, places=9)
        h0 = np.cross(x0[0:3], x0[3:6])
        np.testing.assert_allclose(np.cross(x[0:3], x[3:6]), h0, atol=1e-9 * np.linalg.norm(h0))

    def test_3_thrust_equal_weight_hovers(self):
        earth = PointMass()
        body = build(earth=earth)
        body.eff.stacked = False
        r = np.array([E.A + 1000.0, 0.0, 0.0])
        mp = 30000.0
        m = body.mass(mp)
        g = np.linalg.norm(earth.gravity(*r))
        cl = body.cluster
        cl.command("one", 1.0, 0.0)
        cl.engines[0].level = m * g / cl.T_vac            # vacuum: T = level T_vac
        q = F.quat_from_axes(r / np.linalg.norm(r), np.array([0.0, 1.0, 0.0]))
        x = state(r, (0.0, 0.0, 0.0), q=q, mp=mp)
        dx, _ = body.evaluate(0.0, x)
        record("m3_hover", np.max(np.abs(dx[3:6])), 1e-9, "acceleration with thrust = weight [m/s$^2$]")
        np.testing.assert_allclose(dx[3:6], 0.0, atol=1e-9)
        np.testing.assert_allclose(dx[10:13], 0.0, atol=1e-12)

    def test_4_torque_free_conserves_angular_momentum(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        x0 = state(R0, (0.0, 0.0, 0.0), w=(0.3, 0.05, -0.02))
        row = body.mm.lookup(x0[13], False)
        I = np.array([row[3], row[4], row[4]])
        H = lambda s: F.rotate(s[6:10], I * np.array(s[10:13]))
        x = fly(body, x0, 100.0, dt=0.005)
        record("m3_torque_free", np.linalg.norm(H(x) - H(x0)) / np.linalg.norm(H(x0)), 1e-8,
               "angular momentum after 100 s, relative")
        np.testing.assert_allclose(H(x), H(x0), rtol=1e-8)
        self.assertAlmostEqual(np.linalg.norm(x[6:10]), 1.0, places=12)

    def test_5_symmetric_thrust_no_lateral_force_or_moment(self):
        body = build(earth=NoGravity())
        cl = body.cluster
        cl.command("nine", 1.0, 0.0)
        for e in cl.engines:
            e.level = 1.0
        _, aux = body.evaluate(0.0, state(R0, (0.0, 0.0, 0.0), mp=400000.0), True)
        self.assertGreater(aux["f_b"][0], 0.0)
        record("m3_symmetric", np.max(np.abs(aux["M_b"])), 1e-6, "moment of nine engines at rest [N m]")
        np.testing.assert_allclose(aux["f_b"][1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(aux["M_b"], 0.0, atol=1e-6)


class TestEnvironment(unittest.TestCase):

    def test_geodetic_roundtrip(self):
        err = 0.0
        for lat, lon, h in ((28.6, -80.6, 0.0), (34.6, -120.6, 70e3), (-45.0, 170.0, 400e3), (89.0, 10.0, 1e3)):
            r = E.geodetic_to_ecef(math.radians(lat), math.radians(lon), h)
            la, lo, hh = E.ecef_to_geodetic(*r)
            err = max(err, abs(hh - h))
            record("env_geodetic", err, 1e-3, "geodetic round trip, height [m]")
            self.assertAlmostEqual(math.degrees(la), lat, delta=1e-7)     # about 1 cm
            self.assertAlmostEqual(math.degrees(lo), lon, delta=1e-9)
            self.assertAlmostEqual(hh, h, delta=1e-3)

    def test_j2_gravity_equator_and_pole(self):
        e = E.Earth()
        ge = np.linalg.norm(e.gravity(E.A, 0.0, 0.0))
        gp = np.linalg.norm(e.gravity(0.0, 0.0, E.B))
        record("env_j2", max(abs(ge - 9.8143), abs(gp - 9.8322)), 0.002,
               "WGS-84 gravitation at equator and pole [m/s$^2$]")
        # WGS-84 gravitation (no centrifugal term): 9.8143 at the equator, 9.8322 at the pole
        self.assertAlmostEqual(ge, 9.8143, delta=0.002)
        self.assertAlmostEqual(gp, 9.8322, delta=0.002)

    def test_us76_tabulated_values(self):
        atm = Atmosphere()
        # U.S. Standard Atmosphere 1976 table, geometric altitude
        err = 0.0
        for z, rho in ((0.0, 1.2250), (11000.0, 0.36480), (20000.0, 0.088910), (50000.0, 0.0010269)):
            err = max(err, abs(atm.state(z)[0] / rho - 1.0))
            record("env_us76", err, 2e-3, "US76 tabulated density, relative")
            self.assertAlmostEqual(atm.state(z)[0] / rho, 1.0, delta=2e-3)
            self.assertAlmostEqual(atm.state(z)[0] / us76(z)[0], 1.0, delta=1e-4)


class TestVehicle(unittest.TestCase):

    def test_dry_mass_and_tanks(self):
        g = Geometry()
        mm = MassModel(g)
        self.assertAlmostEqual(mm.m_dry, P("mass.dry_stage1"), places=6)
        self.assertLess(g.x_lox[1], g.x_s1_top, "tanks must fit inside stage 1")
        cap = mm.tank_capacity()
        self.assertGreaterEqual(cap["lox"] + cap["rp1"], mm.m_prop_full)

    def test_slosh_against_dodge_table(self):
        # Dodge (2000) table 3.2, first mode: (h/R, m1/m_liq, height of m1 / R)
        err = 0.0
        for hr, mr, hm in ((0.5, 0.660, 0.03), (1.0, 0.432, 0.21), (2.0, 0.227, 0.97), (6.0, 0.076, 4.91)):
            m1, h1, _ = slosh_parameters(1000.0, hr, 1.0)
            err = max(err, abs(m1 / 1000.0 - mr))
            record("veh_slosh", err, 0.002, "slosh mass fraction vs Dodge table 3.2")
            self.assertAlmostEqual(m1 / 1000.0, mr, delta=0.002)
            self.assertAlmostEqual(h1, hm, delta=0.01)

    def test_free_free_beam_frequency(self):
        # uniform free-free beam: w1 = 4.730^2 sqrt(EI / (mu L^4))
        g = Geometry()
        mm = MassModel(g)
        beam = Beam(mm, False, n_el=60)
        beam.EI[:] = 1.0e10
        L = beam.x1 - beam.x0
        mu = 1000.0
        beam.line_mass = lambda m_p: np.full(len(beam.EI), mu * L / len(beam.EI))
        om, _ = beam.modes(0.0, 1)
        exact = 4.730041 ** 2 * math.sqrt(1.0e10 / (mu * L ** 4))
        record("veh_beam", abs(om[0] / exact - 1.0), 1e-3, "free-free beam first frequency, relative")
        self.assertAlmostEqual(om[0] / exact, 1.0, delta=1e-3)


class TestAerodynamics(unittest.TestCase):

    def test_pitot_and_friction(self):
        record("aero_pitot", abs(pitot_cp(2.0) - 1.6573), 1e-3, "Rayleigh pitot $C_p$ at Mach 2")
        self.assertAlmostEqual(pitot_cp(2.0), 1.6573, delta=1e-3)
        self.assertAlmostEqual(pitot_cp(0.5), 1.0640, delta=1e-3)
        # Karman-Schoenherr mean friction at Re = 1e8: 0.242/sqrt(Cf) = log10(Re Cf)
        cf = 0.002
        for _ in range(50):
            cf = (0.242 / math.log10(1e8 * cf)) ** 2
        record("aero_friction", abs(skin_friction(0.0, 1e8) / cf - 1.0), 0.04,
               "friction vs Karman-Schoenherr at Re $10^8$, relative")
        self.assertAlmostEqual(skin_friction(0.0, 1e8) / cf, 1.0, delta=0.04)

    def test_slender_body_limit(self):
        # pointed nose on a cylinder, low Mach, small incidence: potential CN
        # slope 2 A_base / S_ref per radian (the viscous term is second order)
        class G:
            r = 1.0
            d = 2.0

            def profile(self, cfg):
                return [(0.0, 1.0), (8.0, 1.0)] + [(8.0 + 4.0 * k / 20, 1.0 - (k / 20) ** 2) for k in range(1, 21)]
        b = BodyAero(G(), "stack")
        cn, _ = b.normal(0.3, 0.5)
        record("aero_slender", abs(cn / math.radians(0.5) - 2.0), 0.05, "slender-body $C_{N\\alpha}$ = 2 per rad")
        self.assertAlmostEqual(cn / math.radians(0.5), 2.0, delta=0.05)

    def test_rate_damping_against_strips(self):
        """The tabulated rate damping against the strips evaluated at their
        perturbed local velocities, nose-first, broadside and engine-first:
        the moment opposes the rate at every incidence."""
        aero = Aerodynamics(Geometry())
        rho, a, mu, V, w = 0.41, 299.5, 1.46e-5, 500.0, 0.05

        def strips(cfg, u, x_cg):
            b = aero.bodies[cfg]
            My = 0.0
            for k, x in enumerate(b.xm):
                r = x - x_cg
                ul = (u[0], u[1], u[2] - w * r)               # rate (0, w, 0): w x (r, 0, 0)
                Vl = math.sqrt(ul[0] ** 2 + ul[1] ** 2 + ul[2] ** 2)
                up = math.hypot(ul[1], ul[2])
                al = math.degrees(math.atan2(up, ul[0]))
                N = b.strip_normal(Vl / a, al)[k] * 0.5 * rho * Vl * Vl * aero.S
                My += -r * (-N * ul[2] / up)                  # (r,0,0) x (0,0,Fz)
            return My

        errs = []
        for cfg, x_cg, al in (("stack", 30.0, 5.0), ("booster", 17.0, 95.0), ("booster", 17.0, 175.0)):
            u = (V * math.cos(math.radians(al)), 0.0, V * math.sin(math.radians(al)))
            dm = aero.body(cfg, u, (0.0, w, 0.0), x_cg, rho, a, mu, False, 0.0)[1][1] - \
                aero.body(cfg, u, (0.0, 0.0, 0.0), x_cg, rho, a, mu, False, 0.0)[1][1]
            ds = strips(cfg, u, x_cg) - _strips0(aero, cfg, u, x_cg, rho, a)
            self.assertLess(dm, 0.0)
            self.assertLess(ds, 0.0)
            errs.append(abs(dm / ds - 1.0))
        record("aero_damping", max(errs), 0.05, "rate damping vs strips at 5, 95 and 175\\textdegree, relative")
        self.assertLess(max(errs), 0.05)

    def test_engine_first_booster_is_statically_stable(self):
        aero = Aerodynamics(Geometry())
        cn, cm = aero.bodies["booster"].normal(0.8, 175.0)
        x_cp = cm * aero.l / cn
        x_cg = MassModel(Geometry()).lookup(2000.0, False)[2]
        self.assertGreater(x_cp, x_cg, "centre of pressure must sit aft of the cg in the flow")


class TestEffectors(unittest.TestCase):

    def test_tvc_and_roll_produce_requested_moment(self):
        body = build(earth=NoGravity())
        cl = body.cluster
        cl.command("nine", 1.0, 0.0)
        for e in cl.engines:
            e.level = 1.0
        alloc = Allocator(cl, body.rcs, body.aero, body.mm.geom)
        x = state(R0, (0.0, 0.0, 0.0), mp=300000.0)
        _, aux = body.evaluate(0.0, x, True)
        M_req = np.array([2e4, 3e6, -2e6])
        alloc.allocate(M_req, aux["thrust"], aux["xcg"], 0.0, 0.0, False, -1.0)
        for i, e in enumerate(cl.engines):
            e.gimbal = list(cl.gimbal_cmd[i])
        _, aux = body.evaluate(0.0, x, True)
        record("eff_tvc", np.max(np.abs(np.array(aux["M_b"]) - M_req) / np.abs(M_req)), 2e-3,
               "TVC and roll moment vs request, relative")
        np.testing.assert_allclose(aux["M_b"], M_req, rtol=2e-3, atol=50.0)

    def test_gridfins_produce_requested_moment_sign(self):
        atm = Atmosphere()
        body = build(atm=atm)
        body.eff.stacked = False
        body.eff.config = "booster"
        body.eff.fins_deployed = True
        r = np.array([E.A + 15000.0, 0.0, 0.0])
        up = r / np.linalg.norm(r)
        v = np.cross([0, 0, body.earth.omega], r) - 500.0 * up
        q = F.quat_from_axes(up, np.array([0.0, 1.0, 0.0]))       # engine first, falling
        x = state(r, v, q=q, mp=5000.0)
        _, a0 = body.evaluate(0.0, x, True)
        alloc = Allocator(body.cluster, body.rcs, body.aero, body.mm.geom)
        M_req = np.array([1e4, 2e5, -2e5])
        alloc.allocate(M_req, 0.0, a0["xcg"], a0["qbar"], a0["mach"], True, 1.0)
        body.eff.fins = alloc.fin_cmd
        _, a1 = body.evaluate(0.0, x, True)
        dM = np.array(a1["M_b"]) - np.array(a0["M_b"])
        self.assertTrue(np.all(np.sign(dM) == np.sign(M_req)), dM)
        record("eff_fins", np.max(np.abs(dM - M_req) / np.abs(M_req)), 0.25,
               "grid-fin moment vs linearised request, relative")
        np.testing.assert_allclose(dM, M_req, rtol=0.25)


class TestSloshAndBending(unittest.TestCase):

    def _powered(self, slosh, flex):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        body.eff.slosh, body.eff.flex = slosh, flex
        cl = body.cluster
        cl.command("three", 1.0, 0.0)
        for i in (0, 1, 5):
            cl.engines[i].level = 1.0
        return body

    def test_slosh_coupled_mode_in_dynamics(self):
        """Started on a mode of the exact rigid-body-plus-two-pendula model
        (rigid part, LOX and RP-1 slosh masses on springs, thrust along the
        body), the 6-DOF must stay in that mode and oscillate at its
        frequency (evaluated at the mean mass of the run, the engines
        draining it): a missing coupling term shows as another frequency."""
        from scipy.linalg import eig
        body = self._powered(True, False)
        body.zeta_slosh = 0.0

        def exact(mp):
            x0 = state(R0, (0.0, 0.0, 0.0), mp=mp)
            a = body.evaluate(0.0, x0, True)[1]["f_b"][0]
            row = body.mm.lookup(mp, False, True)
            m, Mr, xcg, Ip = row[0], row[1], row[2], row[4]
            mi, li = [row[5], row[8]], [row[6] - xcg, row[9] - xcg]
            ki = [row[7] * a, row[10] * a]
            c = -sum(mm_ * l for mm_, l in zip(mi, li)) / Mr
            M, K = np.zeros((4, 4)), np.zeros((4, 4))
            M[0, 0], M[0, 1], M[1, 1] = Mr, -Mr * c, Ip - Mr * c * c
            K[0, 1], K[0, 2], K[0, 3] = Mr * a, -ki[0], -ki[1]
            for j in range(2):
                K[1, 2 + j] = (li[j] - c) * ki[j] + mi[j] * a
                M[2 + j, 0], M[2 + j, 1], M[2 + j, 2 + j] = mi[j], -mi[j] * li[j], mi[j]
                K[2 + j, 2 + j], K[2 + j, 1] = ki[j], mi[j] * a
            w2, V = eig(K, M)
            return [(math.sqrt(np.real(w)), np.real(V[:, k])) for k, w in enumerate(w2)
                    if np.real(w) > 1e-6]

        mp = 60000.0
        worst = 0.0
        for w0, vec in exact(mp):
            vec = vec / np.max(np.abs(vec[2:])) * 0.02          # 2 cm of slosh
            xs = state(R0, (0.0, 0.0, 0.0), mp=mp)
            th = vec[1]
            xs[6:10] = [math.cos(0.5 * th), 0.0, math.sin(0.5 * th), 0.0]
            xs[15], xs[19] = vec[2], vec[3]
            idx = 15 if abs(vec[2]) >= abs(vec[3]) else 19
            dt, t, zs, ts = 0.002, 0.0, [], []
            for _ in range(int(4.0 * 2.0 * math.pi / w0 / dt)):
                xs, _ = body.step(t, xs, dt)
                t += dt
                zs.append(xs[idx])
                ts.append(t)
            z = np.array(zs)
            cross = np.where(np.diff(np.sign(z)) != 0)[0]
            tc = [ts[i] - z[i] * dt / (z[i + 1] - z[i]) for i in cross]
            w_sim = math.pi / np.mean(np.diff(tc))
            w_ex = min((w for w, _ in exact(0.5 * (mp + xs[13]))), key=lambda w: abs(w - w0))
            worst = max(worst, abs(w_sim / w_ex - 1.0))
        record("dyn_slosh", worst, 0.005,
               "coupled slosh modes in the 6-DOF vs the exact two-pendulum model, relative")
        self.assertLess(worst, 0.005)

    def test_aerodynamic_modal_force(self):
        """The generalised aerodynamic force on the first mode, from the
        weights tabulated with the mode, equals the strip-by-strip sum of
        the normal-force model times the mode shape."""
        from f9sim.structures import Beam
        mm = MassModel(Geometry())
        aero = Aerodynamics(Geometry())
        worst = 0.0
        for stacked, cfg in ((True, "stack"), (False, "booster")):
            ft = FlexTable(mm, stacked)
            bd = aero.bodies[cfg]
            beam = Beam(mm, stacked)
            for frac in (0.9, 0.3, 0.05):
                mp = frac * mm.m_prop_full
                row = ft.lookup(mp)
                _, sh = beam.modes(mp, 1)
                sh = sh[0]
                if sh[0][-1] < 0:
                    sh = (-sh[0], -sh[1])
                ph = np.interp(bd.xm, beam.nodes, sh[0])
                for mach, al in ((0.8, 6.0), (1.6, 20.0), (2.0, 172.0), (0.5, 90.0)):
                    direct = float(np.sum(ph * bd.strip_normal(mach, al))) * bd.S_ref
                    a = math.radians(al)
                    ap = a if al <= 90.0 else math.pi - a
                    km = 1.0 + bd.k_nose_sup * min(max(mach - 1.0, 0.0), 1.0)
                    wpp, wpn = (row[8], row[9]) if al <= 90.0 else (row[10], row[11])
                    mc = mach * math.sin(a)
                    tab = math.sin(2 * ap) * math.cos(0.5 * ap) * (km * wpp + bd.kappa_bt * wpn) \
                        + bd.corr.eta(bd.fineness, mc) * bd.corr.crossflow_cd(mc) * math.sin(a) ** 2 * row[12]
                    worst = max(worst, abs(tab - direct) / max(abs(direct), 1e-6))
        record("dyn_aero_modal", worst, 0.02,
               "aerodynamic generalised force on the first mode vs strip sum, relative")
        self.assertLess(worst, 0.02)

    def test_bending_frequency_in_dynamics(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        body.eff.flex = True
        x = state(R0, (0.0, 0.0, 0.0), mp=100000.0)
        x[23] = 0.01
        dt = 0.002
        zs, ts, t = [], [], 0.0
        for _ in range(1500):
            x, _ = body.step(t, x, dt)
            t += dt
            zs.append(x[23])
            ts.append(t)
        w_exp = body.flex_tables[False].lookup(100000.0)[0]
        cross = np.where(np.diff(np.sign(zs)) > 0)[0]
        period = np.mean(np.diff(np.array(ts)[cross]))
        record("dyn_bending", abs(2.0 * math.pi / period / w_exp - 1.0), 0.01,
               "bending frequency in the 6-DOF vs eigenvalue, relative")
        self.assertAlmostEqual(2.0 * math.pi / period / w_exp, 1.0, delta=0.01)


class TestIntegrator(unittest.TestCase):

    def test_rk4_order_on_a_coast_arc(self):
        """A tumbling booster coasting 160 s above the atmosphere (J2 gravity,
        torque-free rotation): the classical Runge-Kutta solution converges
        at fourth order in position and attitude."""
        earth = E.Earth()
        body = build(earth=earth)
        body.eff.stacked = False
        r0 = np.array([E.A + 120e3, 0.0, 0.0])
        x0 = state(r0, (400.0, 1800.0, 600.0), w=(0.01, 0.02, -0.015), mp=8000.0)
        def flown(dts):
            out = {}
            for dt in dts:
                x = list(x0)
                for k in range(int(round(160.0 / dt))):
                    x, _ = body.step(k * dt, x, dt)
                out[dt] = np.array(x)
            return [out[a] - out[b] for a, b in zip(dts, dts[1:])]
        # position converges so fast that steps of seconds reach round-off:
        # its order is measured on coarse steps, the attitude's on fine ones
        e = [np.linalg.norm(d[0:3]) for d in flown((16.0, 8.0, 4.0, 2.0))]
        q = [np.linalg.norm(d[6:10]) for d in flown((2.0, 1.0, 0.5, 0.25))]
        order = min(math.log2(e[0] / e[1]), math.log2(e[1] / e[2]), math.log2(q[0] / q[1]),
                    math.log2(q[1] / q[2]))
        record("int_order", abs(4.0 - order), 0.3, "RK4 observed order on a coast arc, |4 - p|")
        self.assertGreater(order, 3.7)


class TestNavigation(unittest.TestCase):

    def test_ins_with_perfect_increments_tracks_truth(self):
        earth = E.Earth()
        body = build(earth=earth)
        body.eff.stacked = False
        r0 = np.array([E.A + 80e3, 0.0, 0.0])
        x = state(r0, (300.0, 1500.0, -200.0), w=(0.0, 0.02, 0.01), mp=5000.0)
        nav = Navigator(earth, x[0:3], x[3:6], x[6:10])
        dt = 0.005
        t = 0.0
        for _ in range(int(60.0 / dt)):
            xn, (a1, a2, a3, a4) = body.step(t, x, dt)
            gm = 0.5 * (np.array(a2["gyro"]) + np.array(a3["gyro"]))
            fm = 0.5 * (np.array(a2["f_b"]) + np.array(a3["f_b"]))
            dth = dt / 6 * (np.array(a1["gyro"]) + 4 * gm + np.array(a4["gyro"]))
            dv = dt / 6 * (np.array(a1["f_b"]) + 4 * fm + np.array(a4["f_b"]))
            nav.propagate(dth, dv, dt)
            x, t = xn, t + dt
        record("nav_ins", np.linalg.norm(nav.r - x[0:3]), 0.05,
               "INS on exact increments, 60 s tumbling coast [m]")
        self.assertLess(np.linalg.norm(nav.r - x[0:3]), 0.05)
        self.assertLess(np.linalg.norm(nav.v - x[3:6]), 0.002)
    def test_strapdown_closure_in_the_simulator(self):
        """Error-free IMU, no aiding, filter started on the truth: the sensor
        model must be the exact kinematics of the IMU point (lever arm, centre
        of mass migration, gravity gradient, bending of the sensor station),
        so the mechanisation follows it for the first minute of ascent."""
        from f9sim.sim import Config, Simulation
        for flex in (False, True):
            s = Simulation("saocom1a", Config(perfect_nav=True, align=False, radar=False,
                                              gnss_outages=((-1e9, 1e9),), imu_grade=0.0,
                                              slosh=True, flex=flex, t_max=60.0))
            x = s.x
            xcg = s.mm.lookup(x[13], True, True)[2]
            r0, v0, _ = s._imu_point(x, xcg)
            s.nav = Navigator(s.earth, r0, v0, np.array(x[6:10]), grade=0.0)
            res = s.run()
            record("nav_closure_%s" % ("flex" if flex else "rigid"), np.linalg.norm(res.nav_r[-1] - res.r_imu[-1]),
                   0.05, "strapdown closure in the simulator, 60 s ascent, %s [m]" % ("bending" if flex else "rigid"))
            self.assertLess(np.linalg.norm(res.nav_r[-1] - res.r_imu[-1]), 0.05)
            self.assertLess(np.linalg.norm(res.nav_v[-1] - res.v_imu[-1]), 0.005)


class TestLegs(unittest.TestCase):

    def test_crush_core_absorbs_force_times_stroke(self):
        legs = Legs(Geometry())
        legs.deployed = True
        m, v, dt = 6000.0, 4.0, 1e-5           # one leg's share of the stage
        z, energy = 0.0, 0.5 * m * v * v
        for _ in range(200000):
            Nf = legs.contact([z + legs.stroke[0], 1, 1, 1], [-v, 0, 0, 0], [(0, 0)] * 4, dt)[0][0]
            v -= Nf / m * dt
            z -= v * dt
            if v <= 0:
                break
        absorbed = legs.stroke[0] * legs.F_crush
        record("legs_energy", abs(absorbed / energy - 1.0), 0.05, "crush-core energy vs kinetic energy, relative")
        self.assertAlmostEqual(absorbed / energy, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
