"""Paired full-flight checks. Each flight has an isolated process and parameter ledger.

    OPENBLAS_NUM_THREADS=1 python -m analysis.project3_flight_verify --workers 2
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import pickle
import subprocess
from queue import SimpleQueue
import sys
from types import SimpleNamespace

import numpy as np

from f9sim.frames import quat_to_dcm
from f9sim.guidance import landing_state
from f9sim.propulsion import RCS
from f9sim.sim import Config, Simulation
from .common import plt
from .project3 import PROBLEM, run_flight


def review_flight(sim, result, summary, output):
    rows = result.guidance_log
    metrics = {'outcome': summary['outcome'], 'landing': summary.get('landing'),
               'terminal_pass': summary['assessment']['terminal_pass'], 'pass': summary['assessment']['pass'],
               'failed_checks': [key for key, value in summary['assessment']['checks'].items() if not value],
               'miss_m': summary.get('miss'), 'lateral_speed_m_s': summary.get('v_lat'),
               'vertical_velocity_error_m_s': summary['assessment']['errors'].get('vertical_velocity_m_s'),
               'max_compute_ms': summary['assessment']['max_guidance_call_ms'],
               'propellant_kg': summary.get('landing_propellant_used_kg'),
               'rcs_remaining_kg': summary['rcs_gas_remaining'],
               'saturation_time_s': None, 'longest_saturation_s': None,
               'max_command_step_deg': None, 'max_navigation_position_error_m': None,
               'thrust_tracking_rms_n': None, 'plan_tracking_max_m': None}
    if not rows:
        return metrics
    t = np.array([r['time_s'] for r in rows])
    state = np.array([r['truth_state_eci'] for r in rows])
    p, v = [], []
    for ti, xi in zip(t, state):
        pi, vi = landing_state(sim.earth, ti, xi[:3], xi[3:6], sim.fm.target_ecef, sim.fm.target_enu, *sim._deck(ti))
        p.append(pi)
        v.append(vi)
    p, v = np.array(p), np.array(v)
    nav_error = np.linalg.norm(p - np.array([r['estimated_cg_position_enu_m'] for r in rows]), axis=1)
    quat = np.array([r['attitude_command_quat'] for r in rows])
    dots = np.clip(np.abs(np.sum(quat[:-1] * quat[1:], axis=1)), 0, 1)
    steps = np.degrees(2 * np.arccos(dots))
    end = result.contact_t if result.contact_t is not None else result.t[-1]
    dt = np.diff(np.r_[t, max(end, t[-1])])
    saturated = np.array([r['saturated'] and r['engines'] != 'none' for r in rows])
    floor_active = np.array([
        r['source'] in ('zemzev','zemzev_fallback') and r['capture_weight'] > 0 and r['engines'] != 'none'
        and r['time_to_go_s'] > summary['guidance_deadline_s']-r['time_s']+1e-9 for r in rows])
    longest, current = 0.0, 0.0
    for active, interval in zip(saturated, dt):
        current = current + interval if active else 0.0
        longest = max(longest, current)
    commanded = np.array([r['commanded_thrust_n'] for r in rows])
    delivered = np.array([r['delivered_thrust_n'] for r in rows])
    cutoff = next((r['time_s'] for r in rows if r['engines'] == 'none'), None)
    cutoff_cause = 'guidance' if cutoff is not None else 'no_cutoff'
    if cutoff is None and result.contact_t is not None:
        cutoff = result.contact_t
        cutoff_cause = 'first_contact'
    after_cutoff = result.t >= (cutoff if cutoff is not None else end)
    metrics.update(saturation_time_s=float(dt @ saturated), longest_saturation_s=float(longest),
                   applied_zemzev_floor_active_s=float(dt @ floor_active),
                   max_command_step_deg=float(steps.max()) if len(steps) else 0.0,
                   max_command_step_time_s=float(t[1:][np.argmax(steps)]) if len(steps) else None,
                   max_navigation_position_error_m=float(nav_error.max()),
                   thrust_tracking_rms_n=float(np.sqrt(np.mean((commanded-delivered)**2))),
                   engine_cutoff_time_s=cutoff,
                   engine_cutoff_cause=cutoff_cause,
                   post_cutoff_max_tilt_deg=float(result.tilt[after_cutoff].max()),
                   post_cutoff_max_rate_deg_s=float(np.degrees(np.linalg.norm(result.x[after_cutoff,10:13],axis=1)).max()),
                   settling_time_s=None if result.contact_t is None else float(result.t[-1]-result.contact_t))
    plan_errors = np.full(len(t), np.nan)
    if sim.fm.pdg is not None and sim.fm.pdg.plans:
        plans = sim.fm.pdg.plans
        starts = [record['time_s'] for record in plans]
        for i, row in enumerate(rows):
            if row['planned_acceleration_m_s2'] is None:
                continue
            record = plans[np.searchsorted(starts, t[i], side='right')-1]
            plan = record['plan']
            k = np.searchsorted(plan['time_s'], t[i], side='right')-1
            tau = t[i]-plan['time_s'][k]
            step = plan['time_s'][k+1]-plan['time_s'][k]
            total = (plan['velocity_m_s'][k+1]-plan['velocity_m_s'][k])/step
            predicted = plan['position_m'][k]+tau*plan['velocity_m_s'][k]+0.5*tau**2*total
            plan_errors[i] = np.linalg.norm(predicted-p[i])
        if np.any(np.isfinite(plan_errors)):
            metrics['plan_tracking_max_m'] = float(np.nanmax(plan_errors))
    # A control-rate replay preserves actual pose and command at the same instant.
    replay = {'target_ecef_m': sim.fm.target_ecef.tolist(), 'target_enu': sim.fm.target_enu.tolist(),
              'frames': rows, 'milestones': summary['milestones']}
    (output/'replay.json').write_text(json.dumps(replay,indent=2,allow_nan=False))
    fig, axes = plt.subplots(3,2,figsize=(11,10),layout='constrained')
    axes[0,0].plot(t,p[:,2])
    if sim.fm.pdg is not None and sim.fm.pdg.plans:
        first_plan=sim.fm.pdg.plans[0]['plan']
        axes[0,0].lines[0].set_label('actual')
        axes[0,0].plot(first_plan['time_s'],first_plan['position_m'][:,2],'--',label='initial plan')
        axes[0,0].legend()
    axes[0,0].set_ylabel('CG height (m)')
    axes[0,1].plot(t,v)
    axes[0,1].set_ylabel('ENU velocity (m/s)')
    axes[1,0].plot(t,commanded/1000,label='command')
    axes[1,0].plot(t,delivered/1000,label='delivered')
    post_contact = result.t >= end
    if np.any(post_contact):
        axes[1,0].plot(result.t[post_contact], result.thrust[post_contact]/1000, label='post-contact delivered')
    axes[1,0].set_ylabel('Thrust (kN)')
    axes[1,0].legend()
    axes[1,1].plot(t,summary['guidance_deadline_s']-t,label='fixed deadline remaining')
    axes[1,1].plot(t,[r['time_to_go_s'] for r in rows],linestyle=':',label='regularized ZEM/ZEV')
    axes[1,1].plot(t,[r['capture_time_s'] for r in rows],label='capture estimate')
    axes[1,1].set_ylabel('Time to go (s)')
    axes[1,1].legend()
    axes[2,0].plot(t,nav_error,label='navigation position error')
    if np.any(np.isfinite(plan_errors)):
        axes[2,0].plot(t,plan_errors,label='planned/actual position error')
    axes[2,0].set_ylabel('Error (m)')
    axes[2,0].legend()
    axes[2,1].plot(t[1:],steps,label='command step')
    landing_samples = result.t >= t[0]
    axes[2,1].plot(result.t[landing_samples],result.tilt[landing_samples],label='actual tilt')
    axes[2,1].set_ylabel('Angle (deg)')
    axes[2,1].legend()
    for axis in axes.flat:
        axis.set_xlabel('Flight time (s)')
        axis.set_xlim(t[0],result.t[-1])
        axis.grid(alpha=0.2)
        for key in ('blend_start','capture_complete','contact'):
            point=summary['milestones'].get(key)
            if point is not None:
                axis.axvline(point['time_s'],color='0.6',linestyle=':',linewidth=0.7)
    fig.savefig(output/'flight_review.png',dpi=140)
    plt.close(fig)
    # Pose samples replay the largest command change and both handover events.
    instants=[t[0] if metrics['max_command_step_time_s'] is None else metrics['max_command_step_time_s']]
    instants += [summary['milestones'][key]['time_s'] for key in ('blend_start','capture_complete','contact')
                 if summary['milestones'].get(key) is not None]
    indices=list(dict.fromkeys(int(np.argmin(np.abs(t-instant))) for instant in instants))
    fig,axes=plt.subplots(1,len(indices),figsize=(4*len(indices),4),squeeze=False,layout='constrained')
    for axis,i in zip(axes[0],indices):
        rotation=sim.fm.target_enu@sim.earth.eci_to_ecef(t[i])
        body_frame=rotation@quat_to_dcm(state[i,6:10])
        center=sim.mm.lookup(state[i,13],False,sim.cfg.slosh,sim.body.gas_mass(state[i]))[2]
        endpoints=np.array([p[i]+(station-center)*body_frame[:,0]
                            for station in (sim.geom.x_base,sim.geom.x_booster_top)])
        axis.plot(endpoints[:,0],endpoints[:,2],linewidth=3,label='body axis')
        axis.plot(p[i,0],p[i,2],'ko',markersize=3)
        if any(event[1]=='legs' and event[0]<=t[i] for event in result.events):
            pads=np.array([p[i]+body_frame@(np.array(pad)-[center,0,0]) for pad in sim.legs.pads_body()])
            axis.scatter(pads[:,0],pads[:,2],marker='x',color='green',label='footpads')
        command_axis=rotation@quat_to_dcm(quat[i])[:,0]
        axis.plot([p[i,0],p[i,0]+12*command_axis[0]],
                  [p[i,2],p[i,2]+12*command_axis[2]],'--',color='orange',label='command axis')
        axis.axhline(0,color='black',linewidth=0.6)
        axis.set_xlim(p[i,0]-35,p[i,0]+35)
        axis.set_ylim(p[i,2]-35,p[i,2]+35)
        axis.set_aspect('equal')
        axis.set(title=f'{t[i]:.2f} s',xlabel='East (m)',ylabel='Height (m)')
        axis.grid(alpha=0.2)
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/'replay_samples.png',dpi=140)
    plt.close(fig)
    return metrics


def run_worker(case_name,algorithm,output,cpu,cases=None):
    cases=PROBLEM['flight_verification_cases'] if cases is None else cases
    if cpu is not None:
        os.sched_setaffinity(0,{cpu})
    case=next(c for c in cases if c['name']==case_name)
    config=dict(PROBLEM['flight']['config'],**case['config'])
    config['guidance']=algorithm
    config.setdefault('rcs_layout', RCS.DEFAULT_LAYOUT)
    config.setdefault('rcs_gas_initial', 'unlimited')
    output.mkdir(parents=True,exist_ok=True)
    (output/'settings.json').write_text(json.dumps({'case':case,'config':config,'algorithm':algorithm,
                                                   'cpu':cpu,'problem':PROBLEM},indent=2))
    sim,result,summary=run_flight(case['mission'],config,case['seed'],output)
    metrics=review_flight(sim,result,summary,output)
    metrics.update(case=case_name,algorithm=algorithm,mission=case['mission'])
    (output/'review.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))


def aggregate(output,cases=None):
    cases=PROBLEM['flight_verification_cases'] if cases is None else cases
    records=[]
    pairs=[]
    handovers=[]
    for case in cases:
        starts=[]
        targets=[]
        for algorithm in ('zemzev','pdg'):
            directory=output/case['name']/algorithm
            path=directory/'review.json'
            if path.exists():
                records.append(json.loads(path.read_text()))
                summary=json.loads((directory/'flight_summary.json').read_text())
                source_counts=summary.get('guidance_source_counts',{})
                records[-1].update(pdg_attempts=summary.get('pdg_attempts'),
                                   pdg_accepted_plans=summary.get('pdg_accepted_plans'),
                                   fallback_calls=source_counts.get('zemzev_fallback',0))
                starts.append(summary['milestones'].get('landing_start'))
                for name in ('landing_start','blend_start','capture_complete','contact'):
                    point=summary['milestones'].get(name)
                    row={'case':case['name'],'algorithm':algorithm,'event':name,'reached':point is not None}
                    if point is not None:
                        row.update(time_s=point['time_s'],weight=point['zemzev_weight'],
                                   estimated_state_time_s=point['estimated_state_time_s'])
                        for axis,value in zip(('e','n','u'),point['cg_position_error_m']):
                            row['cg_'+axis+'_error_m']=value
                        for axis,value in zip(('e','n','u'),point['velocity_error_m_s']):
                            row['velocity_'+axis+'_error_m_s']=value
                        for axis,value in zip(('e','n','u'),point['pad_center_position_enu_m']):
                            row['pad_'+axis+'_m']=value
                    handovers.append(row)
                replay_path=directory/'replay.json'
                targets.append(json.loads(replay_path.read_text())['target_ecef_m'] if replay_path.exists() else None)
            else:
                records.append({'case':case['name'],'algorithm':algorithm,'outcome':'execution_error','pass':False})
        equal=False
        difference=None
        navigation_difference=None
        target_difference=None
        if len(starts)==2 and all(starts):
            difference=float(np.max(np.abs(np.array(starts[0]['truth_state_eci'])-starts[1]['truth_state_eci'])))
            navigation_difference=max(
                float(np.max(np.abs(np.array(starts[0][key])-starts[1][key])))
                for key in ('estimated_cg_position_enu_m','estimated_cg_velocity_enu_m_s'))
            if len(targets)==2 and all(value is not None for value in targets):
                target_difference=float(np.max(np.abs(np.array(targets[0])-targets[1])))
            equal=(abs(starts[0]['time_s']-starts[1]['time_s'])<1e-9 and difference<1e-9
                   and navigation_difference<1e-9 and target_difference is not None and target_difference<1e-9)
        pairs.append({'case':case['name'],'same_landing_initial_state':equal,'max_state_difference':difference,
                      'max_navigation_state_difference':navigation_difference,'max_target_difference_m':target_difference})
    report={'records':records,'initial_state_pairs':pairs,'case_count':len(cases),
            'comparison_mode':'paired_full_flights','segment_restart_used':False}
    (output/'flight_comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    handover_fields=['case','algorithm','event','reached','time_s','weight','estimated_state_time_s',
                     'cg_e_error_m','cg_n_error_m','cg_u_error_m',
                     'velocity_e_error_m_s','velocity_n_error_m_s','velocity_u_error_m_s','pad_e_m','pad_n_m','pad_u_m']
    with (output/'handover_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=handover_fields)
        writer.writeheader()
        writer.writerows(handovers)
    fields=['case','algorithm','mission','outcome','landing','terminal_pass','pass','miss_m','lateral_speed_m_s',
            'vertical_velocity_error_m_s','max_compute_ms','propellant_kg','rcs_remaining_kg','saturation_time_s',
            'longest_saturation_s','applied_zemzev_floor_active_s','max_command_step_deg','max_navigation_position_error_m','thrust_tracking_rms_n',
            'plan_tracking_max_m','engine_cutoff_time_s','engine_cutoff_cause','post_cutoff_max_tilt_deg','post_cutoff_max_rate_deg_s',
            'settling_time_s','max_command_step_time_s','pdg_attempts','pdg_accepted_plans','fallback_calls','failed_checks']
    with (output/'flight_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout='constrained')
    names = [case['name'] for case in cases]
    positions = np.arange(len(names))
    limits = PROBLEM['terminal_limits']
    for axis, key, label, limit in zip(
            axes, ('miss_m','lateral_speed_m_s','vertical_velocity_error_m_s'),
            ('Horizontal position error (m)','Horizontal velocity error (m/s)','Vertical velocity error (m/s)'),
            (limits['horizontal_position_m'],limits['horizontal_velocity_m_s'],limits['vertical_velocity_m_s'])):
        for shift, algorithm in ((-0.18,'zemzev'),(0.18,'pdg')):
            values = [next(row for row in records if row['case']==name and row['algorithm']==algorithm).get(key)
                      for name in names]
            axis.bar(positions+shift,[np.nan if value is None else value for value in values],
                     width=0.36,label=algorithm)
        axis.axhline(limit,color='black',linestyle='--',linewidth=0.8)
        axis.set_ylabel(label)
        axis.grid(axis='y',alpha=0.2)
    axes[0].legend()
    axes[-1].set_xticks(positions,[name.replace('_',' ') for name in names],rotation=35,ha='right')
    fig.savefig(output/'comparison_limits.png',dpi=150)
    plt.close(fig)
    return report


def refresh_reviews(output,cases=None):
    cases=PROBLEM['flight_verification_cases'] if cases is None else cases
    """Recreate reviews from saved flight states and checked plans."""
    for case in cases:
        for algorithm in ('zemzev', 'pdg'):
            directory = output / case['name'] / algorithm
            if not (directory / 'flight.pkl').exists():
                continue
            settings = json.loads((directory / 'settings.json').read_text())
            with (directory / 'flight.pkl').open('rb') as stream:
                run = pickle.load(stream)
            summary = json.loads((directory / 'flight_summary.json').read_text())
            if not run['guidance_log']:
                continue
            replay = json.loads((directory / 'replay.json').read_text())
            recorded = run.get('job', {}).get('cfg', settings['config'])
            sim = Simulation(case['mission'], Config.from_recorded_flight(recorded), seed=case['seed'])
            sim.fm.set_target(np.array(replay['target_ecef_m']))
            if sim.fm.pdg is not None:
                for filename in summary['pdg_plan_files']:
                    with np.load(directory / filename) as stored:
                        plan = {key: stored[key] for key in stored.files}
                    sim.fm.pdg.plans.append({'time_s': float(plan['time_s'][0]), 'plan': plan})
            series = run['series']
            result = SimpleNamespace(guidance_log=run['guidance_log'], contact_t=run['contact_t'],
                                     t=series['t'], x=series['x'], tilt=series['tilt'], thrust=series['thrust'],
                                     events=run['events'])
            metrics = review_flight(sim, result, summary, directory)
            metrics.update(case=case['name'], algorithm=algorithm, mission=case['mission'])
            (directory / 'review.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('build/sensitivity'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--worker')
    parser.add_argument('--algorithm',choices=('zemzev','pdg'))
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--review-only', action='store_true')
    parser.add_argument('--suite', choices=('flight_verification_cases','uncertainty_flight_cases'), default='flight_verification_cases')
    args=parser.parse_args()
    cases=PROBLEM[args.suite]
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.worker and args.algorithm is None:
        parser.error('--worker requires --algorithm')
    if args.worker:
        run_worker(args.worker,args.algorithm,args.output,args.cpu,cases)
        return
    args.output.mkdir(parents=True,exist_ok=True)
    if args.review_only:
        refresh_reviews(args.output,cases)
        aggregate(args.output,cases)
        return
    if args.summarize:
        aggregate(args.output,cases)
        return
    cpus=sorted(os.sched_getaffinity(0))[:max(1,args.workers)]
    available=SimpleQueue()
    for cpu in cpus:
        available.put(cpu)
    def launch(case):
        cpu=available.get()
        try:
            launch_pair(case,cpu)
        finally:
            available.put(cpu)
    def launch_pair(case,cpu):
        for algorithm in ('zemzev','pdg'):
            directory=args.output/case['name']/algorithm
            directory.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,'-m','analysis.project3_flight_verify','--worker',case['name'],
                     '--algorithm',algorithm,'--output',str(directory),'--cpu',str(cpu),'--suite',args.suite]
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            with (directory/'execution.log').open('w') as stream:
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
            print(case['name'],algorithm,'complete' if result.returncode==0 else 'execution_error',flush=True)
    # One pair per worker keeps parameter ledgers isolated and timing conditions matched.
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures=[pool.submit(launch,case) for case in cases]
        for future in as_completed(futures):
            future.result()
    aggregate(args.output,cases)


if __name__=='__main__':
    main()
