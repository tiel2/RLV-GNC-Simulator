"""Run MC-1: paired SAOCOM-1A nominal flights with sensor seeds varied.

From simulator/: python -m analysis.project3_mc1 --output build/mc1_100
"""
import argparse
import copy
from pathlib import Path

from .project3_pipeline import (resolve_jobs, new_output, start_campaign,
                               execute_jobs, postprocess)
from .project3_provenance import write_json


def make_jobs(first_seed=1000, samples=100):
    jobs = []
    for seed in range(first_seed, first_seed + samples):
        pair = resolve_jobs(['sensitivity'], '6dof', ['nominal'], seed=seed)
        for job in pair:
            job = copy.deepcopy(job)
            job['suite'] = 'mc1'
            job['case'] = f'seed_{seed}'
            job['case_spec']['name'] = job['case']
            job['sample_index'] = seed - first_seed
            jobs.append(job)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-seed', type=int, default=1000)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.samples < 1 or args.first_seed < 0 or args.workers < 1:
        parser.error('samples/workers must be positive and first-seed nonnegative')
    output = new_output(args.output)
    jobs = make_jobs(args.first_seed, args.samples)
    selection = dict(experiment='MC-1', mission='saocom1a', samples=args.samples,
                     first_seed=args.first_seed, algorithms=['zemzev', 'pdg'],
                     workers=args.workers, randomization='existing sensor and alignment streams only',
                     execution='paired algorithms sequentially on assigned CPU; single-thread BLAS',
                     assessment='unchanged Project 3 terminal and overall criteria')
    campaign = start_campaign(output, 'execute', selection)
    write_json(output / 'samples.json', [dict(sample_index=i, sensor_seed=args.first_seed+i,
               engine_thrust=[1.0]*9) for i in range(args.samples)])
    # The first five pairs are also part of the final sample set.
    pilot = min(10, len(jobs))
    execute_jobs(output, campaign, jobs[:pilot], args.workers)
    if any(j['execution_status'] != 'completed' for j in campaign['jobs']):
        raise RuntimeError('pilot execution error; inspect logs before continuing')
    print('Pilot complete; continuing unchanged configuration.', flush=True)
    if len(jobs) > pilot:
        execute_jobs(output, campaign, jobs[pilot:], args.workers)
    issues = postprocess(output, campaign, no_plots=True)
    print('Campaign postprocessing complete; issues:', issues, flush=True)
    return int(bool(issues))


if __name__ == '__main__':
    raise SystemExit(main())
