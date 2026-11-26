"""Initial-state sensitivities and paired navigation/model uncertainty flights.

    OPENBLAS_NUM_THREADS=1 python -m analysis.project3_uncertainty --workers 2
    python -m analysis.project3_uncertainty --summarize
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from f9sim.earth import Earth
from f9sim.frames import quat_to_dcm
from f9sim.guidance import GuidanceInput, solve_zem_zev
from f9sim.pdg import solve_pdg
from f9sim.sim import Config, Simulation
from .project3 import PROBLEM
from .project3_compare import run_comparison


def serialize_input(inputs):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(inputs).items()}


def frozen_input_check(snapshot, solver="slsqp"):
    """Give exactly one saved filter snapshot to both algorithms without advancing the plant."""
    inputs = GuidanceInput(**snapshot)
    before = serialize_input(inputs)
    analytical = solve_zem_zev(inputs)
    optimized = solve_pdg(inputs, solver=solver, time_budget_s=PROBLEM['uncertainty_design']['frozen_input_audit_budget_s'])
    if serialize_input(inputs) != before:
        raise RuntimeError('guidance mutated the shared estimated-state input')
    digest = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    return {'input_sha256': digest, 'zemzev_status': analytical.status,
            'pdg_status': optimized.status, 'pdg_diagnostics': optimized.diagnostics,
            'same_input_object': True, 'input_unchanged': True}


def summarize(output):
    directory = output / 'full_flight'
    comparison = json.loads((directory / 'flight_comparison.json').read_text())
    rows, paired_inputs = [], []
    earth = Earth()
    for case in PROBLEM['uncertainty_flight_cases']:
        hashes = []
        for algorithm in ('zemzev','pdg'):
            folder = directory / case['name'] / algorithm
            audit_path = folder / 'input_audit.json'
            if not audit_path.exists():
                rows.append({'case':case['name'], 'algorithm':algorithm, 'status':'execution_error'})
                hashes.append(None)
                continue
            audit = json.loads(audit_path.read_text())
            # Older run files retain the exact final tank state and settings.
            # Recover auxiliary audit fields without repeating the flight.
            if 'throttle_min' not in audit:
                settings = json.loads((folder / 'settings.json').read_text())
                model = Simulation(case['mission'], Config.from_recorded_flight(settings['config']),
                                   seed=case['seed'])
                audit.update(throttle_min=model.cluster_fsw.throttle_min,
                             throttle_max=model.cluster_fsw.throttle_max, tilt_limit_rad=model.fm.tilt_land)
                with (folder / 'flight.pkl').open('rb') as stream:
                    stored = pickle.load(stream)
                audit['main_propellant_final_kg'] = float(stored['series']['x'][-1,13])
                audit['auxiliary_field_source'] = 'saved_config_models_and_final_raw_state'
                audit_path.write_text(json.dumps(audit,indent=2,allow_nan=False))
            summary = json.loads((folder / 'flight_summary.json').read_text())
            calls = json.loads((folder / 'guidance_log.json').read_text())
            frozen = None
            snapshot = audit['snapshots'].get('landing_start')
            if snapshot is not None:
                settings = json.loads((folder / 'settings.json').read_text())['config']
                frozen = frozen_input_check(snapshot, solver=settings.get('pdg_solver', 'slsqp'))
            hashes.append(None if frozen is None else frozen['input_sha256'])
            events_path = folder / 'pdg_events.json'
            events = json.loads(events_path.read_text()) if events_path.exists() else []
            throttle_violations, tilt_violations = 0, 0
            maximum_mass_error = 0.0
            if calls:
                target = np.array(json.loads((folder / 'replay.json').read_text())['target_enu'])
                for call in calls:
                    maximum_mass_error = max(maximum_mass_error,abs(call['guidance_mass_kg']-call['truth_mass_kg']))
                    if call['engines'] == 'none':
                        continue
                    throttle_violations += int(not audit['throttle_min']-1e-9 <= call['throttle'] <= audit['throttle_max']+1e-9)
                    direction = target @ earth.eci_to_ecef(call['time_s']) @ quat_to_dcm(call['attitude_command_quat'])[:,0]
                    angle = np.arccos(np.clip(direction[2],-1,1))
                    tilt_violations += int(angle > audit['tilt_limit_rad']+1e-6)
            row = {'case':case['name'], 'algorithm':algorithm, 'seed':case['seed'],
                   'outcome':summary['outcome'], 'landing':summary.get('landing'),
                   'terminal_pass':summary['assessment']['terminal_pass'], 'pass':summary['assessment']['pass'],
                   'failed_checks':[key for key,value in summary['assessment']['checks'].items() if not value],
                   'input_source':audit['position_velocity_source'], 'mass_source':audit['mass_source'],
                   'max_mass_input_error_kg':maximum_mass_error if calls else None,
                   'model_audit':{key:value for key,value in audit.items() if key!='snapshots'},
                   'frozen_input_check':frozen, 'throttle_violating_calls':throttle_violations,
                   'tilt_violating_calls':tilt_violations,
                   'solver_status_counts':dict(Counter(event['status'] for event in events)),
                   'postcheck_rejections':sum(event['reason'] in ('independent_postcheck_failed','flight_postcheck_failed') for event in events),
                   'rcs_depleted':summary['rcs_gas_remaining'] is not None and summary['rcs_gas_remaining'] <= 1e-6,
                   'main_propellant_depleted':audit['main_propellant_final_kg'] <= 1e-6}
            (folder / 'uncertainty_audit.json').write_text(json.dumps(row,indent=2,allow_nan=False))
            rows.append(row)
        paired_inputs.append({'case':case['name'], 'landing_inputs_available':all(value is not None for value in hashes),
                              'same_initial_guidance_input':hashes[0] is not None and hashes[0]==hashes[1]})
    counts = {}
    for algorithm in ('zemzev','pdg'):
        selected = [row for row in rows if row['algorithm']==algorithm]
        completed = [row for row in selected if 'outcome' in row]
        counts[algorithm] = {
            'requested_runs':len(selected), 'completed_runs':len(completed),
            'all_criteria_pass':sum(row['pass'] for row in completed),
            'terminal_pass':sum(row['terminal_pass'] for row in completed),
            'outcomes':dict(Counter(row['outcome'] for row in completed)),
            'failed_checks':dict(Counter(check for row in completed for check in row['failed_checks'])),
            'rcs_depleted_runs':sum(row['rcs_depleted'] for row in completed),
            'main_propellant_depleted_runs':sum(row['main_propellant_depleted'] for row in completed),
            'throttle_violating_calls':sum(row['throttle_violating_calls'] for row in completed),
            'tilt_violating_calls':sum(row['tilt_violating_calls'] for row in completed),
            'postcheck_rejections':sum(row['postcheck_rejections'] for row in completed)}
    report = {'design':PROBLEM['uncertainty_design'], 'flight_counts':counts,
              'paired_filter_inputs':paired_inputs, 'full_flight_initial_states':comparison['initial_state_pairs'],
              'rows':rows, 'initial_condition_study':'point_mass/comparison.json'}
    (output / 'uncertainty_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(counts,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path('build/uncertainty'))
    parser.add_argument('--summarize',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.summarize:
        run_comparison(args.output / 'point_mass', cases=PROBLEM['uncertainty_point_mass_cases'])
        command = [sys.executable,'-m','analysis.project3_flight_verify','--suite','uncertainty_flight_cases',
                   '--output',str(args.output / 'full_flight'),'--workers',str(args.workers)]
        subprocess.run(command,check=True)
    summarize(args.output)


if __name__ == '__main__':
    main()
