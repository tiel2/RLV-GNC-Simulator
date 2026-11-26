"""Reproducibility, missing data, integrity and isolated execution failures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.project3 import PROBLEM
from analysis.project3_metrics import generate_metrics
from analysis.project3_performance import generate_performance
from analysis.project3_pipeline import (execute_jobs, import_sources, labelled_path, new_output,
                                       postprocess, resolve_jobs, validate_inputs)
from analysis.project3_provenance import (TIMING_SCOPE, inventory, object_hash, original_provenance,
                                         snapshot, source_identity, write_json)


class TestPipeline(unittest.TestCase):
    def test_selections_are_explicit_and_do_not_mutate_problem(self):
        before=object_hash(PROBLEM)
        jobs=resolve_jobs(['sensitivity'],'6dof',['nominal'],['pdg'],7,{'t_max':.05})
        self.assertEqual(len(jobs),1)
        self.assertEqual(jobs[0]['case_spec']['seed'],7)
        self.assertEqual(jobs[0]['resolved_config']['guidance'],'pdg')
        self.assertEqual(jobs[0]['resolved_config']['t_max'],.05)
        self.assertEqual(object_hash(PROBLEM),before)
        with self.assertRaisesRegex(ValueError,'unknown cases'):
            resolve_jobs(['baseline'],cases=['typo'])
        with self.assertRaisesRegex(ValueError,'6DOF'):
            resolve_jobs(['baseline'],overrides={'t_max':1})

    def test_snapshot_hash_changes_with_source_and_copies_exact_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'repo'
            (root/'data').mkdir(parents=True)
            (root/'analysis').mkdir()
            (root/'data'/'parameters.json').write_text('{"mass":1}')
            (root/'analysis'/'app.py').write_text('value=1\n')
            output=Path(temporary)/'archive'
            output.mkdir()
            identity=snapshot(output,root)
            self.assertEqual(source_identity(output/'source_snapshot')['sha256'],identity['sha256'])
            (root/'data'/'parameters.json').write_text('{"mass":2}')
            self.assertNotEqual(source_identity(root)['sha256'],identity['sha256'])
            self.assertEqual((output/'source_snapshot/data/parameters.json').read_text(),'{"mass":1}')

    def test_legacy_hashes_do_not_invent_original_code_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'settings.json').write_text('{}')
            p=original_provenance(folder)
            self.assertEqual(p['original_code_status'],'unknown')
            self.assertIsNone(p['source_sha256'])
            (folder/'run_manifest.json').write_text('invalid JSON')
            broken=original_provenance(folder)
            self.assertEqual(broken['original_code_status'],'unknown')
            self.assertIn('original_manifest_error',broken)
            write_json(folder/'run_manifest.json',{'schema_version':1,'original_code_status':'recorded_at_execution',
                                                  'source_sha256':'original','execution_status':'completed'})
            self.assertEqual(original_provenance(folder)['source_sha256'],'original')

    def test_one_worker_error_keeps_other_algorithm_and_same_cpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)
            jobs=resolve_jobs(['baseline'],cases=['nominal'])
            campaign={'source':{'sha256':'snapshot'},'jobs':[]}
            def fake_run(command,**kwargs):
                spec=Path(command[command.index('--worker')+1])
                job=json.loads(spec.read_text())['job']
                if job['algorithm']=='zemzev':
                    raise OSError('test spawn failure')
                write_json(spec.parent/'run_manifest.json',{'schema_version':1,
                    'original_code_status':'recorded_at_execution','source_sha256':'snapshot',
                    'execution_status':'completed','assessment_pass':False})
                return type('Result',(),{'returncode':0})()
            with patch('analysis.project3_pipeline.subprocess.run',side_effect=fake_run):
                execute_jobs(output,campaign,jobs,1)
            self.assertEqual([j['execution_status'] for j in campaign['jobs']],['execution_error','completed'])
            self.assertFalse(campaign['jobs'][1]['assessment_pass'])
            self.assertTrue((output/campaign['jobs'][0]['folder']/'execution.log').exists())

    def test_missing_corrupt_and_physical_failure_keep_separate_denominators(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)
            requests=[{'suite':'new_suite','case':c,'algorithm':'pdg','folder':c} for c in ('timeout','missing','corrupt')]
            physical={'data_status':'no_landing_guidance','source_flight':'timeout','outcome':'timeout',
                      'assessment':{'pass':False}}
            def load(folder):
                if str(folder)=='missing':
                    raise FileNotFoundError('absent')
                if str(folder)=='corrupt':
                    raise ValueError('invalid saved state')
                return None,deepcopy(physical)
            with patch('analysis.project3_metrics.load_flight',side_effect=load):
                result=generate_metrics([],output/'metrics',expected=requests,no_plots=True)
            self.assertEqual(result['available_flights'],1)
            self.assertEqual(result['processing_errors'],2)
            self.assertEqual([r['data_status'] for r in result['results']],
                             ['no_landing_guidance','input_missing','processing_error'])
            compared=generate_performance(output/'metrics',output/'comparison',no_plots=True)
            self.assertEqual(compared['flight_count'],3)
            self.assertEqual(compared['measured_flight_count'],0)
            self.assertEqual(compared['pair_count'],0)
            self.assertIn('| new_suite | pdg | 3 | 1 | 2 | 0 | 1 |',(output/'comparison/REPORT.md').read_text())

    def test_integrity_detects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)
            folder=output/'raw'
            folder.mkdir()
            (folder/'flight.pkl').write_bytes(b'original')
            campaign={'jobs':[{'suite':'s','case':'c','algorithm':'pdg','folder':'raw','artifacts':inventory(folder)}]}
            self.assertEqual(validate_inputs(output,campaign),[])
            (folder/'flight.pkl').write_bytes(b'changed')
            self.assertEqual(validate_inputs(output,campaign)[0]['error'],'missing_or_changed_since_manifest')

    def test_postprocess_uses_recorded_checks_without_running_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'campaign'
            output.mkdir()
            source=Path(temporary)/'raw.json'
            write_json(source,{'records':[{'case':'fresh_name','algorithm':'pdg','execution_status':'completed',
                                          'pass':False,'guidance_status':'infeasible','control_effort_m2_s3':None}]})
            campaign={'jobs':[],'analysis_passes':[],'status':'preparing'}
            import_sources(output,campaign,[],[('new_label',source)])
            with patch('f9sim.pdg.solve_pdg',side_effect=AssertionError('postprocess must not solve')):
                self.assertEqual(postprocess(output,campaign,no_plots=True),0)
                previous=campaign['latest_analysis']
                self.assertEqual(postprocess(output,campaign,no_plots=True),0)
            self.assertNotEqual(previous,campaign['latest_analysis'])
            self.assertTrue((output/previous/'analysis_manifest.json').exists())
            self.assertEqual(campaign['external_point_mass_sources'][0]['original_code_status'],'unknown')
            self.assertFalse(TIMING_SCOPE['computation_delay_advances_dynamics'])
            self.assertFalse(TIMING_SCOPE['hard_wall_clock_preemption'])

    def test_safe_paths_and_output_preservation(self):
        with self.assertRaises(ValueError):
            labelled_path('../escape=/tmp')
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)
            (output/'keep.txt').write_text('original')
            with self.assertRaises(FileExistsError):
                new_output(output)
            self.assertEqual((output/'keep.txt').read_text(),'original')


if __name__=='__main__':
    unittest.main()
