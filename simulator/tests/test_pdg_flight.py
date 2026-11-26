"""Plan lifecycle, flight command conversion and injected solver failures."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.guidance import GuidanceInput, GuidanceOutput
from f9sim.pdg import PDGPlanner, solve_pdg
from f9sim.sim import Config, Simulation


def request():
    return GuidanceInput(0, 2000/51.5, 35000, [100, -60, 1000], [-1, 2, -50],
                         [0, 0, 0], [0, 0, -1.5], [0, 0, -9.80665], 0, 1050000,
                         math.radians(25), 0.02)


class TestPdgFlight(unittest.TestCase):
    def test_engine_off_command_records_first_cutoff_reason_for_both_laws(self):
        for law in ('zemzev', 'pdg'):
            with self.subTest(law=law):
                sim = Simulation('saocom1a', Config(align=False, guidance=law))
                fm = sim.fm
                fm.mode = 'landing_burn'
                for time, height, upward_speed in [(450., 240., 1.2), (451., 10., -2.)]:
                    position = fm.target_ecef + fm.target_enu.T @ [0., 0., height]
                    velocity = fm.target_enu.T @ [0., 0., upward_speed]
                    inertial_velocity = velocity + np.cross([0., 0., sim.earth.omega], position)
                    nav = {'r': sim.earth.ecef_to_eci_vec(time, position),
                           'v': sim.earth.ecef_to_eci_vec(time, inertial_velocity),
                           'q': np.array([1., 0., 0., 0.])}
                    cmd = fm.update(time, nav, 35000., True)
                    self.assertEqual((cmd.engines, cmd.throttle), ('none', 0.))
                    self.assertEqual(fm.diag['guidance_source'], 'engine_cutoff')
                    self.assertEqual(fm.diag['land_cutoff_reason'], 'ascending')

    def test_first_plan_hold_failure_reuse_and_age_expiry(self):
        planner, q = PDGPlanner(time_budget_s=1), request()
        self.assertEqual(planner.command(q, False).diagnostics['source'], 'pdg_plan')
        with patch('f9sim.pdg.solve_pdg', side_effect=RuntimeError('injected')):
            result = planner.command(replace(q, time_s=0.2), True)
        self.assertEqual(result.diagnostics['source'], 'pdg_previous_plan')
        self.assertEqual(result.diagnostics['latest_solver_status'], 'numerical_error')
        self.assertTrue(np.all(np.isfinite(result.acceleration)))
        self.assertEqual(len(planner.events), 2)
        expired = planner.command(replace(q, time_s=0.8), False)
        self.assertIsNone(expired.acceleration)
        self.assertEqual(expired.diagnostics['reason'], 'plan_age_exceeded')
        self.assertEqual(expired.valid_until_s, 0.8)

    def test_delayed_solver_is_rejected_and_previous_plan_remains_available(self):
        q = request()
        planner = PDGPlanner(time_budget_s=1, faults=[{'kind':'delay', 'start_s':0.1, 'end_s':0.3, 'delay_s':0.03}])
        planner.command(q, False)
        planner.budget_s = 0.02
        result = planner.command(replace(q, time_s=0.2), True)
        self.assertEqual(result.diagnostics['source'], 'pdg_previous_plan')
        self.assertEqual(planner.events[-1]['status'], 'timeout')
        self.assertFalse(planner.events[-1]['accepted'])
        self.assertGreater(planner.events[-1]['compute_time_s'], planner.budget_s)

    def test_invalid_vectors_and_deadline_expiry_fall_back(self):
        planner, q = PDGPlanner(time_budget_s=1), request()
        planner.command(q, False)
        invalid = GuidanceOutput(np.full(3,np.nan),0,0,'valid',0.001,{},plan=None)
        with patch('f9sim.pdg.solve_pdg',return_value=invalid):
            result = planner.command(replace(q,time_s=0.2),True)
        self.assertEqual(result.diagnostics['source'], 'pdg_previous_plan')
        self.assertEqual(planner.events[-1]['reason'], 'invalid_solver_output')
        planner.plan['acceleration_m_s2'][:] = np.nan
        result = planner.command(replace(q,time_s=0.3),False)
        self.assertIsNone(result.acceleration)
        self.assertEqual(result.diagnostics['reason'], 'invalid_plan_vector')
        result = planner.command(replace(q,time_s=40),True)
        self.assertIsNone(result.acceleration)
        self.assertEqual(result.diagnostics['reason'], 'deadline_expired')
        short = replace(q, terminal_time_s=0.01, position=[0,0,0], velocity=[0,0,0],
                        target_velocity=[0,0,0], known_acceleration=[0,0,0])
        result = PDGPlanner(time_budget_s=1).command(short, False)
        self.assertIsNone(result.acceleration)
        self.assertEqual(result.diagnostics['reason'], 'plan_expires_before_next_control')

    def test_reported_delay_and_wrong_plan_cannot_be_accepted(self):
        q = request()
        result = solve_pdg(q,time_budget_s=1)
        result.compute_time_s = 2
        planner = PDGPlanner(time_budget_s=1)
        with patch('f9sim.pdg.solve_pdg',return_value=result):
            self.assertIsNone(planner.command(q,False).acceleration)
        self.assertEqual(planner.events[-1]['status'],'timeout')
        result.compute_time_s = 0.001
        result.plan['position_m'][-1,0] += 10
        with patch('f9sim.pdg.solve_pdg',return_value=result):
            self.assertIsNone(planner.command(replace(q,time_s=0.2),True).acceleration)
        self.assertEqual(planner.events[-1]['status'],'numerical_error')

    def test_flight_fallback_uses_navigation_and_single_engine_limits(self):
        sim = Simulation('saocom1a',Config(align=False,flex=False,slosh=False,guidance='pdg',pdg_time_budget_s=0))
        fm, time, mass = sim.fm, 450.0, 35000.0
        fm.mode='landing_burn'
        position_e=fm.target_ecef+fm.target_enu.T@[20.,-10.,1000.]
        velocity_e=fm.target_enu.T@[0.,0.,-50.]
        r=np.array(sim.earth.ecef_to_eci_vec(time,position_e))
        v=np.array(sim.earth.ecef_to_eci_vec(time,velocity_e+np.cross([0,0,sim.earth.omega],position_e)))
        attitude, throttle=fm._landing(time,r,v,mass,np.array([0.,1.,0.]),True)
        self.assertEqual(fm.diag['guidance_source'],'zemzev_fallback')
        self.assertTrue(np.all(np.isfinite(attitude)))
        self.assertGreaterEqual(throttle,fm.cl.throttle_min-1e-10)
        self.assertLessEqual(throttle,fm.cl.throttle_max+1e-10)
        before=fm.diag['guidance_zem'].copy()
        r+=np.array(sim.earth.ecef_to_eci_vec(time,fm.target_enu.T@[10.,0.,0.]))
        fm._landing(time,r,v,mass,np.array([0.,1.,0.]),False)
        self.assertLess(fm.diag['guidance_zem'][0],before[0]-9.9)
