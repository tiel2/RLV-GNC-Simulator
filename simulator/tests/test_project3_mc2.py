"""MC-2: reproducible sampling, experimental controls, truth-only thrust."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
import numpy as np
from analysis.project3_mc1 import make_jobs as nominal_jobs
from analysis.project3_mc2 import sample_inputs,make_jobs,prepare,load_prepared
from f9sim.sim import Simulation,Config

class TestMC2(unittest.TestCase):
    def test_reproducible_prefix_stable_unadjusted_samples(self):
        s=sample_inputs()
        self.assertEqual(s,sample_inputs())
        self.assertEqual(s[:3],sample_inputs(samples=3))
        self.assertNotEqual(s,sample_inputs(thrust_seed=20261205))
        a=np.array([r['engine_thrust'] for r in s])
        self.assertEqual(a.shape,(100,9));self.assertTrue(np.all(a>0))
        self.assertNotEqual(float(a.mean()),1.0)
        self.assertEqual([r['sensor_seed'] for r in s],list(range(1000,1100)))
        for kw in [dict(samples=0),dict(first_seed=-1),dict(sigma=-1),dict(sigma=float('nan'))]:
            with self.assertRaises(ValueError):sample_inputs(**kw)

    def test_only_thrust_changes_and_paired_samples_are_independent_copies(self):
        s=sample_inputs();before=copy.deepcopy(s);jobs=make_jobs(s)
        self.assertEqual(len(jobs),200)
        for new,old in zip(jobs,nominal_jobs()):
            self.assertEqual(new['seed'],old['seed'])
            c=copy.deepcopy(new['resolved_config']);f=c.pop('dispersions')['engine_thrust'];c['dispersions']=None
            self.assertEqual(c,old['resolved_config'])
            self.assertEqual(new['case_spec']['config']['dispersions']['engine_thrust'],f)
        for a,b in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(a['resolved_config']['dispersions'],b['resolved_config']['dispersions'])
        jobs[0]['resolved_config']['dispersions']['engine_thrust'][0]=9
        self.assertNotEqual(jobs[0]['resolved_config']['dispersions'],jobs[1]['resolved_config']['dispersions'])
        self.assertEqual(s,before)

    def test_truth_only_thrust_preserves_sensor_draws(self):
        r=sample_inputs(samples=1)[0]
        a=Simulation('saocom1a',Config(),seed=r['sensor_seed'])
        b=Simulation('saocom1a',Config(dispersions={'engine_thrust':r['engine_thrust']}),seed=r['sensor_seed'])
        self.assertEqual(b.cluster.perturb,r['engine_thrust'])
        self.assertEqual(b.cluster_fsw.perturb,[1.0]*9)
        self.assertEqual(a.radar.bias,b.radar.bias);self.assertEqual(a.radar.sf,b.radar.sf)
        np.testing.assert_array_equal(a.imu.bg0,b.imu.bg0)
        np.testing.assert_array_equal(a.imu.ba0,b.imu.ba0)

    def test_zero_sigma_and_invalid_engine_vectors(self):
        self.assertTrue(all(r['engine_thrust']==[1.0]*9 for r in sample_inputs(samples=3,sigma=0)))
        with self.assertRaises(ValueError):make_jobs([])
        with self.assertRaises(ValueError):make_jobs([dict(sample_index=0,sensor_seed=1000,engine_thrust=[1]*8)])

    def test_preparation_never_executes_and_modified_samples_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'prepared'
            campaign={'source':{'sha256':'test'},'campaign_id':'test-id','jobs':[]}
            with patch('analysis.project3_mc2.source_identity',return_value={'sha256':'test'}), \
                 patch('analysis.project3_mc2.verify_mc1',return_value={'checked_jobs':4}), \
                 patch('analysis.project3_mc2.start_campaign',return_value=campaign), \
                 patch('analysis.project3_mc2.execute_jobs') as execute, \
                 contextlib.redirect_stdout(io.StringIO()):
                prepare(output,Path(temporary)/'mc1',samples=2)
                execute.assert_not_called()
                saved,jobs=load_prepared(output)
                self.assertEqual(saved['status'],'prepared')
                self.assertEqual(len(jobs),4)
                self.assertEqual(len(list(output.glob('runs/*/*/*/job.json'))),4)
                self.assertFalse(list(output.rglob('flight_summary.json')))
                data=json.loads((output/'samples.json').read_text())
                data[0]['engine_thrust'][0]=1.02
                (output/'samples.json').write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'prepared file changed'):
                    load_prepared(output)

if __name__=='__main__':unittest.main()
