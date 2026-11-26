"""Matched vertical-only terminal trial. Run one case, law and mode per invocation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .project3 import evaluate_terminal
from f9sim.frames import quat_to_dcm
from f9sim.guidance import landing_state
from f9sim.structures import Legs
from f9sim.sim import Config, Simulation


SUITES = {'nominal': 'sensitivity', 'asds_ref': 'sensitivity',
          'navigation_bias': 'uncertainty', 'gravity_high': 'uncertainty'}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(campaign, output, case, law, mode):
    folder = campaign/'runs'/SUITES[case]/case/law
    job = json.loads((folder/'job.json').read_text())['job']
    archived = json.loads((folder/'guidance_log.json').read_text())[0]
    state = json.loads((folder/'input_audit.json').read_text())['snapshots']['landing_start']
    config = Config.from_recorded_flight(job['resolved_config'] | {'vertical_contact_mode': mode})
    sim = Simulation(job['mission'], config, seed=job['seed'])
    result = sim.run()
    summary = result.summary()
    log = result.guidance_log
    np.testing.assert_allclose(log[0]['truth_state_eci'], archived['truth_state_eci'], rtol=0, atol=1e-8)
    snap = result.guidance_rows['landing_start']['guidance_input']
    for key, expected in state.items():
        np.testing.assert_allclose(getattr(snap, key), expected, rtol=0, atol=1e-8)
    t_contact = result.contact_t
    if t_contact is None:
        raise ValueError(f'No first contact in {case}, {law}, {mode}')
    max_call = max(r['guidance_time_s'] for r in log)
    score = evaluate_terminal(summary['pad_center_enu_m'], summary['cg_velocity_deck_enu_m_s'], max_call, summary)
    row = dict(case=case, law=law, mode=mode, seed=job['seed'], rcs=config.rcs_gas_initial,
               entry_s=snap.time_s, first_contact_s=t_contact, miss_m=summary['miss'],
               vertical_position_error_m=abs(summary['pad_center_enu_m'][2]), lateral_m_s=summary['v_lat'],
               sink_m_s=summary['v_sink'], terminal_pass=score['terminal_pass'], overall_pass=score['pass'],
               failed_checks='|'.join(k for k, passed in score['checks'].items() if not passed),
               settling=summary['landing'], max_call_ms=max_call*1000,
               rcs_used_kg=summary['rcs_gas'], entry_verified=True)
    samples = []
    uncompressed_pads = np.asarray(Legs(sim.geom).pads_body())
    for r in log:
        pred = r.get('contact_prediction')
        if r['time_s'] >= t_contact or pred is None:
            continue
        x, time = r['truth_state_eci'], r['time_s']
        pos, v = landing_state(sim.earth, time, x[:3], x[3:6], sim.fm.target_ecef, sim.fm.target_enu,
                             *sim._deck(time))
        up_body = quat_to_dcm(x[6:10]).T @ sim.earth.eci_to_ecef(time).T @ sim.fm.up_t
        actual_cg = sim.mm.lookup(x[13], False, config.slosh, sim.body.gas_mass(x))[2]
        actual_clearance = pos[2] + np.min(uncompressed_pads @ up_body) - actual_cg * up_body[0]
        # Truth and eventual first contact enter only this post-flight scoring.
        samples.append(dict(case=case, law=law, mode=mode, mission_s=time,
                            actual_time_to_contact_s=t_contact-time, **pred,
                            actual_clearance_m=actual_clearance, actual_sink_at_sample_m_s=-v[2],
                            commanded_thrust_n=r["commanded_thrust_n"], delivered_thrust_n=r["delivered_thrust_n"],
                            actual_contact_sink_m_s=summary['v_sink']))
    output.mkdir(parents=True, exist_ok=True)
    stem = f'{case}_{law}_{mode}'
    write_csv(output/(stem+'_trace.csv'), samples)
    (output/(stem+'.json')).write_text(json.dumps(row, indent=2)+'\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=SUITES)
    parser.add_argument('law', choices=('zemzev', 'pdg'))
    parser.add_argument('mode', choices=('observe', 'predict'))
    parser.add_argument('--campaign', type=Path, default=Path('build/unlimited_full'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.campaign, args.output, args.case, args.law, args.mode)
