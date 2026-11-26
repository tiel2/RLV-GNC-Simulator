"""Comparison denominators, missing values, interval costs and pair fairness."""
from copy import deepcopy
import unittest

import numpy as np

from analysis.project3_performance import (aggregate, describe, paired_delta,
                                          phase_statistics, solver_statistics)


class TestPerformance(unittest.TestCase):
    def test_missing_measurements_are_not_zero_cost_or_zero_error(self):
        self.assertEqual(describe([None,0,2]),{'count':2,'median':1.,'min':0.,'max':2.})
        self.assertEqual(describe([None])['count'],0)
        self.assertIsNone(describe([None])['median'])
        with self.assertRaises(ValueError):
            describe([np.nan])

    def test_phase_costs_partition_last_partial_interval(self):
        result=phase_statistics([0,.02,.04,.05],.055,[1,.5,0,1],[True,True,True,False],
                                [[0,0,2],[0,0,3],[0,0,4],[0,0,0]])
        self.assertAlmostEqual(sum(r['duration_s'] for r in result.values()),.055)
        self.assertAlmostEqual(sum(r['control_effort_m2_s3'] for r in result.values()),.42)
        self.assertAlmostEqual(result['engine_off']['duration_s'],.005)
        self.assertAlmostEqual(result['capture']['control_effort_m2_s3'],.16)

    def test_timeout_feasibility_and_missing_postcheck_remain_distinct(self):
        checked={'passed':True,'terminal_position_error_m':1e-10,'terminal_velocity_error_m_s':1e-11}
        events=[{'accepted':True,'status':'valid','reason':None,'diagnostics':{'postcheck':checked}},
                {'accepted':False,'status':'timeout','reason':'compute_budget','diagnostics':{'postcheck':checked}},
                {'accepted':False,'status':'infeasible','reason':'moment_bound','diagnostics':{}}]
        result=solver_statistics(events)
        self.assertEqual((result['attempts'],result['accepted'],result['rejected']),(3,1,2))
        self.assertEqual(result['postcheck_passed'],2)
        self.assertEqual(result['postcheck_not_available'],1)
        self.assertEqual(result['postcheck_failed'],0)
        self.assertFalse(result['all_attempts_accepted'])
        self.assertFalse(solver_statistics([])['all_attempts_accepted'])

    def record(self):
        return {'suite':'step9','case':'example','algorithm':'zemzev','outcome':'landed',
                'assessment':{'pass':True,'terminal_pass':True,
                              'checks':{'position':True,'velocity':True,'settled':True}},
                'terminal':{'horizontal_position_error_m':1,'horizontal_velocity_error_m_s':.2,
                            'vertical_velocity_error_m_s':.3},
                'fuel':{'main_propellant_used_kg':100},'cost':{'control_effort_m2_s3':200},
                'timing':{'guidance':{'count':10,'over_budget_calls':0,'median_ms':.2,'max_ms':1}},
                'constraints':{'tilt':{'violation_time_s':0}},
                'diagnostic':{'deadline_s':30,'mission':'saocom1a','seed':0,'config':{'guidance':'zemzev'}}}

    def test_aggregate_includes_failures_with_overlapping_checks(self):
        good=self.record()
        bad=deepcopy(good)
        bad['outcome']='unsettled'
        bad['assessment']={'pass':False,'terminal_pass':False,
                           'checks':{'position':True,'velocity':False,'settled':False}}
        bad['terminal']['horizontal_position_error_m']=3
        result=aggregate([good,bad])[0]
        self.assertEqual((result['total'],result['passed'],result['failed']),(2,1,1))
        self.assertEqual(result['failure_checks_nonexclusive'],{'velocity':1,'settled':1})
        self.assertEqual(result['position_m']['median'],2)
        self.assertEqual(result['guidance_calls'],20)

    def test_pair_requires_common_input_and_retains_unevaluated_delta(self):
        z=self.record()
        p=deepcopy(z)
        p['algorithm']='pdg'
        p['diagnostic']['config']['guidance']='pdg'
        p['fuel']['main_propellant_used_kg']=99
        p['terminal']['horizontal_position_error_m']=None
        h={'t_control_s':np.array([1.]),'mass_estimate_kg':np.array([35000.])}
        for key in ('position_enu_m','velocity_enu_m_s','estimated_position_enu_m','estimated_velocity_enu_m_s'):
            h[key]=np.array([[0.,0.,1.]])
        result=paired_delta(z,p,h,deepcopy(h))
        self.assertEqual(result['pdg_minus_zemzev_main_propellant_kg'],-1)
        self.assertIsNone(result['pdg_minus_zemzev_position_m'])
        changed=deepcopy(h)
        changed['estimated_velocity_enu_m_s'][0,2]+=.01
        with self.assertRaisesRegex(ValueError,'initial estimated_velocity'):
            paired_delta(z,p,h,changed)
        p['diagnostic']['deadline_s']=31
        with self.assertRaisesRegex(ValueError,'deadlines'):
            paired_delta(z,p,h,h)


if __name__=='__main__':
    unittest.main()
