"""Offline control experiment on the navigation input to the landing law.

Run from the simulator directory with a saved Project 3 run as the reference:
    python -m analysis.project3_landing_input_check RUN_DIRECTORY OUTPUT.json

The measured endpoint is diagnostic. Only the landing law sees exact CG position
and velocity. Sensors, ignition, attitude control and the physical plant run
normally. The original filtered flight supplies the comparison.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.project3 import evaluate_terminal
from f9sim.sim import Config, Simulation


def run_check(reference):
    job = json.loads((reference / 'job.json').read_text())['job']
    config = Config.from_recorded_flight(job['resolved_config'])
    if config.perfect_nav or not config.navigation:
        raise ValueError('the reference must use the navigation filter')
    first = json.loads((reference / 'guidance_log.json').read_text())[0]
    replay = json.loads((reference / 'replay.json').read_text())
    sim = Simulation(job['mission'], config, seed=job['seed'])
    original_nav = sim._nav_state
    original_landing = sim.fm._landing
    state = None
    entry_checked = False

    def observe_state(x):
        nonlocal state
        state = x
        return original_nav(x)

    def diagnostic_landing(t, r, v, m, y_body, due):
        nonlocal entry_checked
        if not entry_checked:
            np.testing.assert_allclose(t, first['time_s'], rtol=0, atol=1e-8)
            np.testing.assert_allclose(state, first['truth_state_eci'], rtol=0, atol=1e-8)
            np.testing.assert_allclose(sim.fm.target_ecef, replay['target_ecef_m'], rtol=0, atol=1e-8)
            entry_checked = True
        return original_landing(t, np.asarray(state[:3]), np.asarray(state[3:6]), m, y_body, due)

    with patch.object(sim, '_nav_state', observe_state), patch.object(sim.fm, '_landing', diagnostic_landing):
        result = sim.run()
    if not entry_checked:
        raise ValueError('flight never entered landing guidance')
    summary = result.summary()
    rows = result.guidance_log
    off = next((r for r in rows if r['engines'] == 'none'), None)
    score = evaluate_terminal(summary.get('pad_center_enu_m'), summary.get('cg_velocity_deck_enu_m_s'),
                              max(r['guidance_time_s'] for r in rows), summary)
    return {
        'case': job['case'], 'algorithm': config.guidance, 'seed': job['seed'],
        'reference': str(reference), 'input': 'exact CG position and velocity in landing guidance only',
        'matched_entry_time_s': first['time_s'], 'matched_entry_state_and_target_atol': 1e-8,
        'outcome': summary['outcome'], 'landing': summary['landing'],
        'terminal_pass': score['terminal_pass'], 'overall_pass': score['pass'],
        'cutoff_reason': off['engine_cutoff_reason'] if off else None,
        'cutoff_cg_height_m': off['estimated_cg_position_enu_m'][2] if off else None,
        'sink_speed_m_s': summary.get('v_sink'), 'horizontal_miss_m': summary.get('miss'),
        'contact_time_s': result.contact_t,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    record = run_check(args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
