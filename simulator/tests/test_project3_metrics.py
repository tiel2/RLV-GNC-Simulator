"""Endpoint, sampling and masking checks for common flight postprocessing."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from analysis.project3 import evaluate_terminal
from analysis.project3_metrics import held_integral, load_flight, margin_statistics, timing_statistics
from f9sim.params import P
from f9sim.sim import Config, Simulation


class TestCommonMetrics(unittest.TestCase):
    def tearDown(self):
        P.reset_overrides()

    def test_held_cost_includes_last_partial_interval(self):
        self.assertAlmostEqual(held_integral([10,10.02],[4,9],10.03),.17)
        self.assertAlmostEqual(held_integral([10,10.02,10.03],[4,9,1000],10.03),.17)
        with self.assertRaises(ValueError):
            held_integral([10,10.02],[4,9],10.01)

    def test_engine_off_does_not_violate_positive_lower_bound(self):
        result=margin_statistics([0,-100,-2],[True,False,True],[0,.02,.04],.05,1)
        self.assertEqual(result['max_violation'],2)
        self.assertAlmostEqual(result['violation_time_s'],.01)
        self.assertAlmostEqual(result['bound_time_s'],.02)
        self.assertIsNone(margin_statistics([-100],[False],[0],1,1)['min_margin'])

    def test_runtime_statistics_use_actual_calls_and_budget(self):
        result=timing_statistics([1,1.02,1.04],[.001,.002,.030],.020)
        self.assertEqual(result['count'],3)
        self.assertEqual(result['median_ms'],2)
        self.assertEqual(result['max_ms'],30)
        self.assertEqual(result['over_budget_calls'],1)
        self.assertAlmostEqual(result['median_rate_hz'],50)
        self.assertEqual(timing_statistics([],[],.02)['count'],0)
        self.assertIsNone(timing_statistics([],[],.02)['median_ms'])
        with self.assertRaises(ValueError):
            timing_statistics([1,1],[.001,.002],.02)
        with self.assertRaises(ValueError):
            timing_statistics([1],[float('nan')],.02)

    def test_raw_contact_and_control_logs_override_sparse_legacy_metrics(self):
        cfg=Config.from_recorded_flight(dict(align=False,slosh=False,flex=False,guidance='pdg'))
        sim=Simulation('saocom1a',cfg,seed=0)
        target=np.array([6378137.,0,0])
        state=np.zeros(27)
        state[:3]=target
        state[6]=1
        state[13]=10000
        state[26]=20
        states=[]
        for prop in (10000,9999,9998):
            x=state.copy()
            x[13]=prop
            states.append(x)
        sim.fm.set_target(target)
        height=sim.mm.lookup(9998,False,False,20)[2]-sim.fm.x_pad
        rotation=sim.earth.eci_to_ecef(10.03)
        states[-1][:3]=rotation.T @ target+np.array([height,0,0])+rotation.T @ sim.fm.target_enu.T @ [.3,.4,.02]
        end_ecef=rotation @ states[-1][:3]
        states[-1][3:6]=rotation.T @ (sim.fm.target_enu.T @ [.1,0,-1.6]+np.cross([0,0,sim.earth.omega],end_ecef))
        rows=[]
        for t,x,a in zip((10.,10.02),states,(2.,3.)):
            rows.append({'time_s':t,'truth_state_eci':x.tolist(),
                         'estimated_cg_position_enu_m':[0,0,30],
                         'estimated_cg_velocity_enu_m_s':[0,0,-1.5],
                         'applied_acceleration_m_s2':[0,0,a],
                         'planned_acceleration_m_s2':None,'engines':'one',
                         'commanded_thrust_n':400000.,'delivered_thrust_n':350000.,
                         'throttle':.6,'saturated':True,'guidance_time_s':.001})
        summary={'outcome':'landed','landing':'nominal','contact_s':10.03,
                 'milestones':{'contact':{'truth_state_eci':states[-1].tolist()}},
                 'target_sink_m_s':1.5,'pad_center_enu_m':[.3,.4,.02],
                 'cg_velocity_deck_enu_m_s':[.1,0,-1.6],
                 'tilt_deg':1,'rate_deg':1,'mp_td':9998,
                 'rcs_gas_initial':100,'rcs_gas_remaining':20,
                 'landing_propellant_used_kg':1.5,'guidance_control_effort_m2_s3':123}
        summary['assessment']=evaluate_terminal(summary['pad_center_enu_m'],summary['cg_velocity_deck_enu_m_s'],.001,summary)
        run={'job':{'cfg':vars(cfg),'key':'saocom1a','seed':0},'guidance_log':rows,
             'pdg_events':[{'time_s':10,'compute_time_s':.002,'reported_compute_time_s':None,
                            'accepted':False,'diagnostics':{}},
                           {'time_s':10.02,'compute_time_s':.004,'reported_compute_time_s':.003,
                            'accepted':False,'diagnostics':{}}],
             'series':{'t':np.array([10.,10.1]),'x':np.array([states[0],states[-1]]),
                       'guidance_active':np.array([True,True]),
                       'guidance_zem':np.ones((2,3)),'guidance_zev':np.ones((2,3))}}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            with (folder/'flight.pkl').open('wb') as stream:
                pickle.dump(run,stream)
            (folder/'flight_summary.json').write_text(json.dumps(summary))
            (folder/'replay.json').write_text(json.dumps({'target_ecef_m':target.tolist()}))
            h,m=load_flight(folder)
        self.assertEqual(m['fuel']['main_propellant_used_kg'],2)
        self.assertAlmostEqual(m['cost']['control_effort_m2_s3'],.17)
        self.assertEqual(m['terminal']['time_s'],10.03)
        self.assertAlmostEqual(m['terminal']['horizontal_position_error_m'],.5)
        self.assertAlmostEqual(m['terminal']['vertical_velocity_error_m_s'],.1)
        self.assertEqual(m['terminal']['velocity_reference'],'CG_relative_to_target_deck')
        self.assertEqual(m['timing']['guidance']['count'],2)
        self.assertEqual(m['timing']['planner']['count'],2)
        self.assertEqual(m['timing']['solver_internal']['count'],1)
        self.assertEqual(m['timing']['solver_internal']['median_ms'],3)
        self.assertEqual(m['planner']['rejected'],2)
        self.assertAlmostEqual(m['guidance_saturation_time_s'],.03)
        np.testing.assert_array_equal(h['diagnostic_time_s'],[10.])
        self.assertTrue(m['assessment']['pass'])


if __name__=='__main__':
    unittest.main()
