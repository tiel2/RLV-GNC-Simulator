"""MC-2: prepare frozen paired engine-thrust samples, then run explicitly.

From simulator/:
  python -m analysis.project3_mc2 prepare --output build/mc2_100_prepared
  python -m analysis.project3_mc2 run --campaign build/mc2_100_prepared
Preparation never executes a flight. Running never redraws samples.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
from .project3_mc1 import make_jobs as nominal_jobs
from .project3_pipeline import new_output, start_campaign, execute_jobs, postprocess
from .project3_provenance import object_hash, source_identity, write_json, sha256


def sample_inputs(first_seed=1000, samples=100, thrust_seed=20261204, sigma=0.01):
    if samples < 1 or first_seed < 0 or thrust_seed < 0 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('invalid sampling settings')
    result = []
    for index in range(samples):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([thrust_seed, index])))
        factors = rng.normal(1.0, sigma, 9)
        if not np.all(np.isfinite(factors) & (factors > 0)):
            raise ValueError('nonphysical engine factor; no clipping or redraw')
        result.append(dict(sample_index=index, sensor_seed=first_seed+index, engine_thrust=factors.tolist()))
    return result


def make_jobs(samples):
    if not samples:
        raise ValueError('empty sample list')
    jobs = []
    for row in samples:
        factors = row['engine_thrust']
        if len(factors) != 9 or not np.all(np.isfinite(factors)) or min(factors) <= 0:
            raise ValueError('expected nine positive engine factors')
        for job in nominal_jobs(row['sensor_seed'], 1):
            job = copy.deepcopy(job)
            job.update(suite='mc2', sample_index=row['sample_index'])
            job['resolved_config']['dispersions'] = {'engine_thrust': list(factors)}
            job['case_spec']['config']['dispersions'] = {'engine_thrust': list(factors)}
            jobs.append(job)
    return jobs


def verify_mc1(mc1, jobs, identity):
    baseline = json.loads((mc1/'campaign.json').read_text())
    if baseline['status'] != 'completed':
        raise ValueError('MC-1 must have a completed campaign')
    changed = [n for n, h in baseline['source']['files'].items() if identity['files'].get(n) != h]
    if changed:
        raise ValueError('MC-1 source/input files changed: '+', '.join(changed))
    for job in jobs:
        recorded = json.loads((mc1/'runs/mc1'/job['case']/job['algorithm']/'job.json').read_text())['job']
        expected = copy.deepcopy(recorded['resolved_config'])
        expected['dispersions'] = job['resolved_config']['dispersions']
        if object_hash(expected) != object_hash(job['resolved_config']):
            raise ValueError('settings differ from MC-1 beyond engine thrust')
        if job['seed'] != recorded['seed'] or job['mission'] != recorded['mission']:
            raise ValueError('MC-1 mission/seed mismatch')
    return dict(campaign_id=baseline['campaign_id'], source_sha256=baseline['source']['sha256'],
                checked_jobs=len(jobs), unchanged_existing_source_files=True,
                settings_difference='dispersions.engine_thrust only')


def prepare(output, mc1, samples=100, first_seed=1000, thrust_seed=20261204, workers=8):
    if workers < 1:
        raise ValueError('workers must be positive')
    inputs = sample_inputs(first_seed, samples, thrust_seed)
    jobs = make_jobs(inputs)
    comparison = verify_mc1(mc1.resolve(), jobs, source_identity())
    output = new_output(output)
    selection = dict(experiment='MC-2', mission='saocom1a', samples=samples, first_seed=first_seed,
        thrust_seed=thrust_seed, workers=workers, algorithms=['zemzev','pdg'],
        distribution='independent N(1, 0.01^2) per engine',
        random_generator='NumPy PCG64(SeedSequence([thrust_seed, sample_index]))',
        truncation='none; reject nonpositive samples without redrawing',
        application='truth engine multipliers fixed from liftoff through landing',
        onboard_engine_factors=[1.0]*9, sensor_randomness='same seeds as MC-1',
        assessment='unchanged Project 3 terminal and overall criteria',
        timing='paired algorithms sequentially on assigned CPU; single-thread BLAS')
    campaign = start_campaign(output, 'execute', selection)
    write_json(output/'samples.json', inputs)
    write_json(output/'jobs.json', jobs)
    for job in jobs:
        write_json(output/'runs'/job['suite']/job['case']/job['algorithm']/'job.json',
                   dict(job=job, source_sha256=campaign['source']['sha256']))
    a = np.array([r['engine_thrust'] for r in inputs])
    summary = dict(status='prepared_not_executed', planned_jobs=len(jobs), sample_count=samples,
        sensor_seed_range=[first_seed,first_seed+samples-1], distribution=selection,
        mc1_comparison=comparison, campaign_id=campaign['campaign_id'], source_sha256=campaign['source']['sha256'],
        pooled_mean=float(a.mean()), pooled_sample_std=float(a.std(ddof=1)),
        minimum=float(a.min()), maximum=float(a.max()), per_engine_mean=a.mean(axis=0).tolist(),
        per_engine_sample_std=a.std(axis=0,ddof=1).tolist() if samples>1 else None,
        central_engine_index=0, note='Finite-sample moments are not forced to distribution parameters.')
    write_json(output/'preparation_summary.json', summary)
    with (output/'samples.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['sample_index','sensor_seed']+[f'engine_{i}_factor' for i in range(9)])
        w.writerows([r['sample_index'],r['sensor_seed'],*r['engine_thrust']] for r in inputs)
    campaign.update(status='prepared', planned_job_count=len(jobs), mc1_comparison=comparison,
        prepared_files={n:sha256(output/n) for n in ['samples.json','jobs.json','samples.csv','preparation_summary.json']})
    write_json(output/'campaign.json',campaign)
    print(json.dumps(summary,indent=2))
    return output


def load_prepared(output):
    campaign=json.loads((output/'campaign.json').read_text())
    if campaign['status']!='prepared' or campaign['jobs']:
        raise ValueError('campaign must be prepared and not previously executed')
    if source_identity()['sha256']!=campaign['source']['sha256']:
        raise ValueError('source changed since preparation; prepare a fresh campaign')
    for name,digest in campaign['prepared_files'].items():
        if sha256(output/name)!=digest:
            raise ValueError('prepared file changed: '+name)
    inputs=json.loads((output/'samples.json').read_text())
    jobs=json.loads((output/'jobs.json').read_text())
    if object_hash(make_jobs(inputs))!=object_hash(jobs):
        raise ValueError('job settings do not match frozen samples')
    return campaign,jobs


def run(output):
    output=output.resolve()
    campaign,jobs=load_prepared(output)
    pilot=min(10,len(jobs));workers=campaign['selection']['workers']
    execute_jobs(output,campaign,jobs[:pilot],workers)
    if any(j['execution_status']!='completed' for j in campaign['jobs']):
        raise RuntimeError('pilot execution error; inspect logs before continuing')
    if len(jobs)>pilot:
        execute_jobs(output,campaign,jobs[pilot:],workers)
    return int(bool(postprocess(output,campaign,no_plots=True)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare',help='freeze inputs and jobs; do not simulate')
    prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--mc1',type=Path,default=Path('build/mc1_100_20261204'))
    prep.add_argument('--samples',type=int,default=100)
    prep.add_argument('--first-seed',type=int,default=1000)
    prep.add_argument('--thrust-seed',type=int,default=20261204)
    prep.add_argument('--workers',type=int,default=8)
    execute=sub.add_parser('run',help='execute a frozen campaign')
    execute.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':
        prepare(args.output,args.mc1,args.samples,args.first_seed,args.thrust_seed,args.workers)
        return 0
    return run(args.campaign)


if __name__=='__main__':
    raise SystemExit(main())
