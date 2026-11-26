"""Deadline/capture separation and paired initial navigation-state checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from analysis.project3_flight_verify import aggregate, review_flight
from analysis.project3 import PROBLEM
from f9sim.guidance import estimate_time_to_go
from f9sim.params import P
from f9sim.sim import Config, Simulation


class TestFlightVerification(unittest.TestCase):
    def test_contact_cutoff_is_scored_when_no_precontact_cutoff_command_exists(self):
        sim = Simulation('saocom1a', Config(align=False, flex=False, slosh=False))
        times = np.array([450.0, 450.02, 450.03, 450.5])
        states = np.tile(sim.x, (len(times), 1))
        rows = []
        for time in times[:2]:
            rows.append({'time_s':float(time), 'truth_state_eci':list(sim.x),
                         'estimated_cg_position_enu_m':[0.0,0.0,0.0],
                         'attitude_command_quat':list(sim.x[6:10]), 'engines':'one',
                         'source':'zemzev', 'time_to_go_s':10.0, 'capture_time_s':10.0,
                         'capture_weight':1.0, 'saturated':False,
                         'commanded_thrust_n':100000.0, 'delivered_thrust_n':90000.0})
        result = SimpleNamespace(guidance_log=rows, t=times, x=states,
                                 tilt=np.array([1.0,1.0,10.0,20.0]),
                                 thrust=np.array([90000.,90000.,40000.,0.]),
                                 contact_t=450.03, events=[])
        summary = {'outcome':'landed','landing':'nominal','rcs_gas_remaining':100.0,
                   'guidance_deadline_s':460.0, 'milestones':{'contact':{'time_s':450.03}},
                   'assessment':{'terminal_pass':True,'pass':True,'checks':{},'errors':{},
                                 'max_guidance_call_ms':1.0}}
        with TemporaryDirectory() as folder:
            metrics = review_flight(sim,result,summary,Path(folder))
        self.assertEqual(metrics['engine_cutoff_time_s'],450.03)
        self.assertEqual(metrics['engine_cutoff_cause'],'first_contact')
        self.assertEqual(metrics['post_cutoff_max_tilt_deg'],20.0)

    def test_fixed_deadline_scale_and_floor_preserve_capture_clock(self):
        sim = Simulation('saocom1a', Config(align=False, flex=False, slosh=False,
                                           guidance='zemzev', landing_time_scale=0.9,
                                           landing_tgo_floor_s=5.0))
        fm, mass = sim.fm, 35000.0
        height = fm.mm.lookup(mass-fm.mm.m_dry, False, False, fm.m_gas)[2]-fm.x_pad
        expected = 450.0+0.9*estimate_time_to_go(1000.0-height, 50.0, fm.v_td)
        position_e = fm.target_ecef+fm.target_enu.T@np.array([20.0,-10.0,1000.0])
        velocity_e = fm.target_enu.T@np.array([0.0,0.0,-50.0])
        clocks = []
        for time in (450.0, 550.0):
            r = np.array(sim.earth.ecef_to_eci_vec(time,position_e))
            v = np.array(sim.earth.ecef_to_eci_vec(time,velocity_e+np.cross([0,0,sim.earth.omega],position_e)))
            fm._landing(time,r,v,mass,np.array([0.0,1.0,0.0]),True)
            self.assertAlmostEqual(fm.diag['guidance_deadline'],expected)
            clocks.append(fm.diag['guidance_capture_time_s'])
        self.assertAlmostEqual(clocks[0],clocks[1])
        self.assertEqual(fm.diag['t_go'],5.0)
        self.assertTrue(np.all(np.isfinite(fm.diag['guidance_accel'])))

    def test_actuator_perturbation_keeps_onboard_model_nominal(self):
        throttle = float(P.record('propulsion.throttle_tau')['value'])
        gimbal = float(P.record('control.tvc_tau')['value'])
        config = Config(align=False, dispersions={'ledger':{'propulsion.throttle_tau':3*throttle,
                                                           'control.tvc_tau':3*gimbal}})
        sim = Simulation('saocom1a',config)
        self.assertEqual(sim.cluster.tau_throttle,3*sim.cluster_fsw.tau_throttle)
        self.assertEqual(sim.cluster.tau_gimbal,3*sim.cluster_fsw.tau_gimbal)

    def test_identical_truth_with_different_navigation_is_not_a_paired_start(self):
        start = {'time_s':0.0,'truth_state_eci':[1.0,2.0,3.0],
                 'estimated_cg_position_enu_m':[0.0,0.0,0.0],
                 'estimated_cg_velocity_enu_m_s':[0.0,0.0,0.0],
                 'zemzev_weight':1.0,'estimated_state_time_s':0.0,
                 'cg_position_error_m':[0.0,0.0,0.0],'velocity_error_m_s':[0.0,0.0,0.0],
                 'pad_center_position_enu_m':[0.0,0.0,0.0]}
        with TemporaryDirectory() as folder, patch('analysis.project3_flight_verify.PROBLEM',
                                                   {'flight_verification_cases':[{'name':'toy'}],
                                                    'terminal_limits':PROBLEM['terminal_limits']}):
            output=Path(folder)
            for algorithm in ('zemzev','pdg'):
                directory=output/'toy'/algorithm
                directory.mkdir(parents=True)
                (directory/'review.json').write_text(json.dumps({'case':'toy','algorithm':algorithm,'pass':True}))
                (directory/'flight_summary.json').write_text(json.dumps({'milestones':{'landing_start':start}}))
                (directory/'replay.json').write_text(json.dumps({'target_ecef_m':[1.0,2.0,3.0]}))
            self.assertTrue(aggregate(output)['initial_state_pairs'][0]['same_landing_initial_state'])
            start['estimated_cg_position_enu_m'][0]=10.0
            (output/'toy'/'pdg'/'flight_summary.json').write_text(json.dumps({'milestones':{'landing_start':start}}))
            pair=aggregate(output)['initial_state_pairs'][0]
            self.assertFalse(pair['same_landing_initial_state'])
            self.assertEqual(pair['max_navigation_state_difference'],10.0)
