"""Finite RCS reserve, mass properties and delivered impulse checks."""
import unittest
from unittest.mock import patch

import numpy as np

from test_physics import NoGravity, R0, build, state
from f9sim.params import P
from f9sim.sim import Config, Simulation


class TestRcsGas(unittest.TestCase):
    def setUp(self):
        P.reset_overrides()

    def test_unlimited_supply_records_use_without_depleting_vehicle_mass(self):
        sim = Simulation("asds_ref", Config(align=False, flex=False, slosh=False))
        self.assertEqual(sim.x[26], 0.0)
        body = sim.body
        body.eff.stacked = False
        x = list(sim.x)
        x[26] = 150.0  # already consumed more than the archived 100 kg reserve
        body.rcs.cmd = (1000.0, 0.0, 0.0)
        end, stages = body.step(0.0, x, 0.005)
        self.assertGreater(end[26], x[26])
        flow = sum(w*a["rcs_mdot"] for w,a in zip((1, 2, 2, 1), stages)) / 6
        self.assertAlmostEqual(end[26] - x[26], 0.005 * flow)
        self.assertEqual(body.gas_mass(x), body.gas_mass(end))
        self.assertTrue(all(a["rcs_gas_remaining"] is None for a in stages))
        self.assertTrue(all(a["rcs_inventory_mdot"] == 0 for a in stages))

    def test_gas_removal_matches_component_mass_properties(self):
        body = build(earth=NoGravity())
        mm = body.mm
        component = next(c for c in mm.dry if c.name == "avionics_rcs")
        original_mass = component.mass
        mp = mm.mp_grid[20]
        for stacked in (False, True):
            for slosh in (False, True):
                for remaining in (0.0, 70.0, 100.0):
                    with self.subTest(stacked=stacked, slosh=slosh, remaining=remaining):
                        row = mm.lookup(mp, stacked, slosh, remaining)
                        try:
                            component.mass = original_mass - (mm.m_gas_initial - remaining)
                            reference = mm.properties(mp, stacked, slosh)
                        finally:
                            component.mass = original_mass
                        np.testing.assert_allclose(row[:5], reference[:5], rtol=1e-12)

    def test_partial_rcs_burn_preserves_main_fuel_and_angular_impulse(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        x = state(R0, (0.0, 0.0, 0.0))
        x[26] = 0.001
        body.rcs.cmd = (1000.0, 0.0, 0.0)
        initial_mass = body.mass(x[13], x[26])
        end, stages = body.step(0.0, x, 0.02)
        self.assertEqual(end[26], 0.0)
        self.assertEqual(end[13], x[13])
        self.assertAlmostEqual(initial_mass - body.mass(end[13], end[26]), x[26])
        self.assertAlmostEqual(0.02 / 6 * sum(w * a["rcs_mdot"]
                               for w, a in zip((1, 2, 2, 1), stages)), x[26])
        inertia = body.mm.lookup(end[13], False, False, end[26])[3]
        impulse = x[26] * body.rcs.isp * body.rcs.g0 * body.rcs.r
        exhaust_impulse = 0.02 / 6 * sum(w * a["rcs_angular_flux"][0]
                                        for w, a in zip((1, 2, 2, 1), stages))
        self.assertAlmostEqual(inertia * end[10] + exhaust_impulse, impulse, delta=1e-7)
        _, aux = body.evaluate(0.02, end, True)
        self.assertEqual(aux["rcs_mdot"], 0.0)
        np.testing.assert_array_equal(aux["rcs"], 0.0)
        np.testing.assert_array_equal(aux["F_b"], 0.0)
        np.testing.assert_array_equal(aux["M_b"], 0.0)

    def test_empty_rcs_does_not_disable_main_engine(self):
        body = build(earth=NoGravity())
        x = state(R0, (0.0, 0.0, 0.0))
        x[26] = 0.0
        body.rcs.cmd = (1000.0, 2000.0, 3000.0)
        body.cluster.engines[0].level = 1.0
        derivative, aux = body.evaluate(0.0, x, True)
        self.assertLess(derivative[13], 0.0)
        self.assertEqual(derivative[26], 0.0)
        self.assertGreater(aux["thrust"], 0.0)
        np.testing.assert_array_equal(aux["rcs"], 0.0)

    def test_cg_and_inertia_rates_follow_both_mass_flows(self):
        body = build(earth=NoGravity())
        mm = body.mm
        mp, gas, main_flow, gas_flow, dt = 20000.0, 60.0, 100.0, 1.0, 1e-4
        for slosh in (False, True):
            before = mm.lookup(mp, False, slosh, gas)
            after = mm.lookup(mp - main_flow * dt, False, slosh, gas - gas_flow * dt)
            cg_rate = mm.xcg_rates(mp, False, main_flow, slosh, gas, gas_flow)[0]
            inertia_rates = mm.inertia_rate(mp, False, main_flow, slosh, gas, gas_flow)
            self.assertAlmostEqual((after[2] - before[2]) / dt, cg_rate, delta=1e-7)
            np.testing.assert_allclose((np.array(after[3:5]) - before[3:5]) / dt,
                                       inertia_rates, rtol=1e-5)

    def test_legacy_state_is_upgraded_with_reference_reserve(self):
        body = build(earth=NoGravity())
        legacy = state(R0, (0.0, 0.0, 0.0))[:26]
        end, _ = body.step(0.0, legacy, 0.005)
        self.assertEqual(len(end), 27)
        self.assertEqual(end[26], body.mm.m_gas_initial)

    def test_fill_setting_changes_launch_mass_and_logs_delivered_rcs(self):
        sim = Simulation("saocom1a", Config(align=False, flex=False, slosh=False,
                                           perfect_nav=True, t_max=0.1, log_rate=100.0,
                                           rcs_gas_initial=0.01))
        self.assertAlmostEqual(sim.body.mass(sim.x[13], sim.x[26]),
                               sim.mm.m_dry + sim.mm.m_prop_full + sim.mm.m_upper
                               - sim.mm.m_gas_initial + 0.01)
        sim.rcs.cmd = (1000.0, 0.0, 0.0)
        with patch.object(sim.alloc, "allocate"):
            result = sim.run()
        empty = result.rcs_gas_remaining == 0.0
        self.assertTrue(np.any(empty))
        np.testing.assert_array_equal(result.rcs_mdot[empty], 0.0)
        np.testing.assert_array_equal(result.rcs[empty], 0.0)
        self.assertAlmostEqual(result.summary()["rcs_gas"], 0.01)
        self.assertEqual(result.summary()["rcs_gas_remaining"], 0.0)
        self.assertGreater(result.x[-1, 13], 0.0)

    def test_navigation_mass_keeps_main_propellant_knowledge_error(self):
        sim = Simulation("saocom1a", Config(align=False, flex=False, slosh=False,
                                           perfect_nav=True, rcs_gas_initial=60.0,
                                           dispersions={"mass_knowledge": 0.1}))
        nav, main_estimate = sim._nav_state(sim.x)
        self.assertGreater(main_estimate, sim.mm_fsw.m_prop_full)
        self.assertAlmostEqual(nav["m"], sim.mm_fsw.m_dry + main_estimate
                               + sim.mm_fsw.m_upper + 60.0 - sim.mm_fsw.m_gas_initial)


if __name__ == "__main__":
    unittest.main()
