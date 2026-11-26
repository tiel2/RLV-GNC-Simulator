"""Compare saved Project 3 flights and trace failure evidence without rerunning dynamics.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m analysis.project3_performance
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import pickle

import numpy as np

from f9sim.earth import Earth
from f9sim.frames import quat_to_dcm
from .common import plt
from .project3_metrics import COLOURS, LABELS, held_integral


def read_json(path):
    return json.loads(Path(path).read_text())


def describe(values):
    """Keep missing data out of numerical averages, retaining the denominator."""
    samples=np.asarray([v for v in values if v is not None],float)
    if np.any(~np.isfinite(samples)):
        raise ValueError('nonfinite performance measurement')
    return {'count':len(samples),'median':float(np.median(samples)) if len(samples) else None,
            'min':float(samples.min()) if len(samples) else None,
            'max':float(samples.max()) if len(samples) else None}


def failed_checks(record):
    return [key for key,value in record['assessment'].get('checks',{}).items() if not value]


def phase_statistics(times,end,weights,active,acceleration):
    weights,active=np.asarray(weights),np.asarray(active,bool)
    masks={'primary':active&(weights>=1),'blend':active&(weights>0)&(weights<1),
           'capture':active&(weights<=0),'engine_off':~active}
    energy=np.sum(np.asarray(acceleration)**2,axis=1)
    return {key:{'duration_s':held_integral(times,mask.astype(float),end),
                 'control_effort_m2_s3':held_integral(times,energy*mask,end)} for key,mask in masks.items()}


def solver_statistics(events):
    postchecks=[e['diagnostics']['postcheck'] for e in events if 'postcheck' in e['diagnostics']]
    return {'attempts':len(events),'accepted':sum(bool(e['accepted']) for e in events),
            'rejected':sum(not e['accepted'] for e in events),
            'all_attempts_accepted':bool(events) and all(e['accepted'] for e in events),
            'statuses':dict(Counter(e['status'] for e in events)),
            'rejection_reasons':dict(Counter(e['reason'] or 'unspecified' for e in events if not e['accepted'])),
            'postcheck_present':len(postchecks),'postcheck_passed':sum(bool(p['passed']) for p in postchecks),
            'postcheck_failed':sum(not p['passed'] for p in postchecks),
            'postcheck_not_available':len(events)-len(postchecks),
            'max_checked_terminal_position_error_m':max((p['terminal_position_error_m'] for p in postchecks),default=None),
            'max_checked_terminal_velocity_error_m_s':max((p['terminal_velocity_error_m_s'] for p in postchecks),default=None)}


def read_evidence(record,common):
    source=Path(record['source_flight'])
    summary=read_json(source/'flight_summary.json')
    settings=read_json(source/'settings.json')
    rows=read_json(source/'guidance_log.json')
    review=read_json(source/'review.json')
    with np.load(common/record['suite']/record['case']/(record['algorithm']+'_history.npz')) as archive:
        h={key:archive[key] for key in archive.files}
    t,end=h['t_control_s'],h['t_nodes_s'][-1]
    duration=end-t[0]
    if len(rows)!=len(t) or not np.allclose([r['time_s'] for r in rows],t,rtol=0,atol=1e-9):
        raise ValueError('raw control timestamps differ from common history')
    dt=np.diff(h['t_nodes_s'])
    p_error=h['estimated_position_enu_m']-h['position_enu_m'][:-1]
    v_error=h['estimated_velocity_enu_m_s']-h['velocity_enu_m_s'][:-1]
    weights=np.asarray([r['capture_weight'] for r in rows])
    phases=phase_statistics(t,end,weights,h['engine_active'],h['acceleration_enu_m_s2'])
    # In older recordings the pre-cutoff guidance law may still be labelled
    # as the source on a tick where the final engine command was off.
    effective_sources=np.array(['engine_cutoff' if r['engines']=='none' else r['source'] for r in rows])
    sources={key:held_integral(t,effective_sources==key,end) for key in np.unique(effective_sources)}
    events=read_json(source/'pdg_events.json') if record['algorithm']=='pdg' else []
    earth=Earth()
    enu=np.asarray(read_json(source/'replay.json')['target_enu'])
    truth=np.asarray([r['truth_state_eci'] for r in rows])
    body_axis=np.array([quat_to_dcm(x[6:10])[:,0] for x in truth])
    command_axis=np.array([quat_to_dcm(r['attitude_command_quat'])[:,0] for r in rows])
    axis_error=np.degrees(np.arccos(np.clip(np.sum(body_axis*command_axis,axis=1),-1,1)))
    actual_tilt=np.degrees(np.arccos(np.clip([
        (enu@earth.eci_to_ecef(time)@axis)[2] for time,axis in zip(t,body_axis)],-1,1)))
    cutoff=review['engine_cutoff_time_s']
    off=np.flatnonzero(~h['engine_active'])
    cutoff_state=None
    if off.size:
        i=off[0]
        cutoff_state={'time_s':float(t[i]),'reason':rows[i].get('engine_cutoff_reason'),
                      'estimated_cg_height_m':float(h['estimated_position_enu_m'][i,2]),
                      'true_cg_height_m':float(h['position_enu_m'][i,2]),
                      'estimated_vertical_velocity_m_s':float(h['estimated_velocity_enu_m_s'][i,2]),
                      'true_vertical_velocity_m_s':float(h['velocity_enu_m_s'][i,2]),
                      'commanded_thrust_n':float(h['command_thrust_n'][i]),
                      'delivered_thrust_n':float(h['delivered_thrust_n'][i])}
    steady=h['engine_active']&(t>=t[0]+1)&(t<(end if cutoff is None else cutoff)-.5)
    tracking=h['command_thrust_n']-h['delivered_thrust_n']
    steady_time=float(dt@steady)
    with (source/'flight.pkl').open('rb') as stream:
        series=pickle.load(stream)['series']
    native_t=np.asarray(series['t'],float)
    native_x=np.asarray(series['x'])
    # All current flights have a stationary target. Subtract configured heave
    # speed as well, so this diagnostic retains the deck-relative convention.
    native_v=native_x[:,3:6]-np.cross([0,0,earth.omega],native_x[:,:3])
    native_deck_v=np.array([enu@earth.eci_to_ecef(time)@v for time,v in zip(native_t,native_v)])
    amplitude,period=settings['config'].get('deck_heave',(0,8))
    native_deck_v[:,2]-=amplitude*(2*np.pi/period)*np.cos(native_t*2*np.pi/period)
    native_speed=np.linalg.norm(native_deck_v,axis=1)
    tail=(native_t>=end)&(native_t>=native_t[-1]-1)
    post=native_t>=end-5e-5
    handovers=[]
    for name,point in summary['milestones'].items():
        if point is None:
            continue
        pe=np.asarray(point['estimated_cg_position_enu_m'])-point['cg_position_enu_m']
        ve=np.asarray(point['estimated_cg_velocity_enu_m_s'])-point['cg_velocity_enu_m_s']
        handovers.append({'event':name,'time_s':point['time_s'],
                         'estimated_state_time_s':point['estimated_state_time_s'],
                         'navigation_time_offset_s':point['time_s']-point['estimated_state_time_s'],
                         'cg_height_error_m':point['cg_position_error_m'][2],
                         'true_vertical_velocity_m_s':point['cg_velocity_enu_m_s'][2],
                         'horizontal_velocity_m_s':float(np.linalg.norm(point['cg_velocity_enu_m_s'][:2])),
                         'estimated_minus_true_position_enu_m':pe.tolist(),
                         'estimated_minus_true_velocity_enu_m_s':ve.tolist(),
                         'capture_weight':point['zemzev_weight']})
    audit=read_json(source/'input_audit.json') if (source/'input_audit.json').exists() else None
    diagnostic={'duration_s':float(duration),'start_s':float(t[0]),'contact_s':float(end),
                'deadline_s':summary['guidance_deadline_s'],
                'contact_minus_deadline_s':float(end-summary['guidance_deadline_s']),
                'contact_sink_m_s':-float(h['velocity_enu_m_s'][-1,2]),
                'navigation_max_position_error_m':float(np.linalg.norm(p_error,axis=1).max()),
                'navigation_max_velocity_error_m_s':float(np.linalg.norm(v_error,axis=1).max()),
                'navigation_last_position_error_enu_m':p_error[-1].tolist(),
                'navigation_last_velocity_error_enu_m_s':v_error[-1].tolist(),
                'last_control_s':float(t[-1]),'phases':phases,'source_duration_s':sources,
                'thrust_tracking_rms_n':float(np.sqrt(dt@(tracking**2)/duration)),
                'steady_thrust_tracking_rms_n':float(np.sqrt(dt@(tracking**2*steady)/steady_time)) if steady_time else None,
                'steady_tracking_window':'engine_on_after_start_plus_1s_before_cutoff_minus_0.5s',
                'max_thrust_axis_tracking_deg':float(axis_error.max()),
                'max_actual_control_sample_tilt_deg':float(actual_tilt.max()),
                'cutoff_s':cutoff,'cutoff_cause':review['engine_cutoff_cause'],
                'first_engine_off_command':cutoff_state,
                'contact_minus_cutoff_s':float(end-cutoff) if cutoff is not None and summary.get('contact_s') is not None else None,
                'post_contact_duration_s':float(summary['t_end']-end),
                'final_deck_relative_cg_speed_m_s':float(native_speed[-1]),
                'last_1s_speed_min_m_s':float(native_speed[tail].min()) if np.any(tail) else None,
                'last_1s_speed_max_m_s':float(native_speed[tail].max()) if np.any(tail) else None,
                'post_cutoff_max_tilt_deg':review['post_cutoff_max_tilt_deg'],
                'post_cutoff_max_rate_deg_s':review['post_cutoff_max_rate_deg_s'],
                'post_contact_max_delivered_thrust_n':float(np.asarray(series['thrust'])[post].max()) if np.any(post) else None,
                'mass_estimate_start_kg':float(h['mass_estimate_kg'][0]),
                'mass_estimate_last_control_kg':float(h['mass_estimate_kg'][-1]),
                'solver':solver_statistics(events),'handovers':handovers,
                'truth_to_onboard_gravity_mu_ratio':audit['gravity_mu_truth']/audit['gravity_mu_onboard'] if audit else None,
                'config':settings['config'],'mission':settings['case']['mission'],'seed':settings['case']['seed'],
                'source_review':str(source/'review.json')}
    plot_data={'h':h,'weights':weights,'actual_tilt_deg':actual_tilt,'axis_error_deg':axis_error,
               'native_post_time_s':native_t[post],'native_post_speed_m_s':native_speed[post],
               'native_post_thrust_n':np.asarray(series['thrust'])[post]}
    return diagnostic,plot_data


METRICS={'position_m':('terminal','horizontal_position_error_m'),
         'horizontal_velocity_m_s':('terminal','horizontal_velocity_error_m_s'),
         'vertical_velocity_m_s':('terminal','vertical_velocity_error_m_s'),
         'main_propellant_kg':('fuel','main_propellant_used_kg'),
         'effort_m2_s3':('cost','control_effort_m2_s3')}


def paired_delta(zem,pdg,z_history,p_history):
    for key in ('t_control_s','position_enu_m','velocity_enu_m_s','estimated_position_enu_m',
                'estimated_velocity_enu_m_s','mass_estimate_kg'):
        if not np.allclose(z_history[key][0],p_history[key][0],rtol=0,atol=1e-8):
            raise ValueError('paired flights have different initial '+key)
    zd,pd=zem['diagnostic'],pdg['diagnostic']
    if abs(zd['deadline_s']-pd['deadline_s'])>1e-8:
        raise ValueError('paired flights have different deadlines')
    zcfg={k:v for k,v in zd['config'].items() if k!='guidance'}
    pcfg={k:v for k,v in pd['config'].items() if k!='guidance'}
    if zd['mission']!=pd['mission'] or zd['seed']!=pd['seed'] or zcfg!=pcfg:
        raise ValueError('paired flights have different comparison conditions')
    result={'suite':zem['suite'],'case':zem['case'],'initial_conditions_match':True,
            'both_pass':zem['assessment']['pass'] and pdg['assessment']['pass'],
            'zemzev_pass':zem['assessment']['pass'],'pdg_pass':pdg['assessment']['pass']}
    for name,(group,key) in METRICS.items():
        zv,pv=(zem.get(group) or {}).get(key),(pdg.get(group) or {}).get(key)
        result['pdg_minus_zemzev_'+name]=None if zv is None or pv is None else pv-zv
    return result


def aggregate(records):
    result=[]
    for suite in sorted({r['suite'] for r in records}):
        for algorithm in COLOURS:
            rows=[r for r in records if r['suite']==suite and r['algorithm']==algorithm]
            if not rows:
                continue
            row={'suite':suite,'algorithm':algorithm,'total':len(rows),
                 'passed':sum(r['assessment']['pass'] for r in rows),
                 'failed':sum(not r['assessment']['pass'] for r in rows),
                 'terminal_passed':sum(r['assessment']['terminal_pass'] for r in rows),
                 'outcomes':dict(Counter(r['outcome'] for r in rows)),
                 'failure_checks_nonexclusive':dict(Counter(k for r in rows for k in failed_checks(r))),
                 'guidance_calls':sum(r['timing']['guidance']['count'] for r in rows),
                 'guidance_over_budget_calls':sum(r['timing']['guidance']['over_budget_calls'] for r in rows),
                 'median_of_flight_guidance_medians_ms':describe([r['timing']['guidance']['median_ms'] for r in rows])['median'],
                 'worst_guidance_call_ms':max(r['timing']['guidance']['max_ms'] for r in rows),
                 'command_constraint_violation_s':sum(c['violation_time_s'] for r in rows for c in r['constraints'].values())}
            for name,(group,key) in METRICS.items():
                row[name]=describe([(r.get(group) or {}).get(key) for r in rows])
            result.append(row)
    return result


def write_csv(path,rows):
    flattened=[]
    def flatten(value,prefix='',target=None):
        target={} if target is None else target
        for key,child in value.items():
            name=prefix+'_'+key if prefix else key
            if isinstance(child,dict):
                flatten(child,name,target)
            elif isinstance(child,list):
                target[name]=json.dumps(child,ensure_ascii=False)
            else:
                target[name]=child
        return target
    for row in rows:
        flattened.append(flatten(row))
    fields=list(dict.fromkeys(k for row in flattened for k in row)) or ['suite','case','algorithm']
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(flattened)


def plot_evidence(pair,path,title):
    fig,axes=plt.subplots(6,len(pair),figsize=(5.5*len(pair),13),layout='constrained',squeeze=False)
    for column,(algorithm,(record,data)) in enumerate(pair.items()):
        h,d=data['h'],record['diagnostic']
        origin=d['start_s']
        t=h['t_control_s']-origin
        ax=axes[:,column]
        ax[0].plot(t,h['position_enu_m'][:-1,2],label='True CG U')
        ax[0].plot(t,h['estimated_position_enu_m'][:,2],ls='--',label='Estimated CG U')
        ax[0].plot(t,h['target_cg_height_m'],ls=':',label='Commanded CG target U')
        ax[1].plot(t,h['velocity_enu_m_s'][:-1,2],label='True vU')
        ax[1].plot(t,h['estimated_velocity_enu_m_s'][:,2],ls='--',label='Estimated vU')
        ax[1].axhline(-1.5,color='black',ls=':',label='Target -1.5 m/s')
        ax[2].plot(t,h['command_thrust_n']/1000,label='Command')
        ax[2].plot(t,h['delivered_thrust_n']/1000,ls='--',label='Delivered')
        ax[2].plot(data['native_post_time_s']-origin,data['native_post_thrust_n']/1000,label='After contact delivered')
        ax[3].plot(t,data['actual_tilt_deg'],label='Actual tilt')
        ax[3].plot(t,np.degrees(h['command_tilt_rad']),ls='--',label='Command tilt')
        ax[3].plot(t,data['axis_error_deg'],ls=':',label='Thrust-axis tracking error')
        ax[4].plot(t,data['weights'],label='Primary-guidance weight')
        if len(h['planner_time_s']):
            ax[4].plot(h['planner_time_s']-origin,np.isfinite(h['planner_objective_m2_s3']).astype(float),'.',label='Accepted plan (1/0)')
        ax[5].plot(data['native_post_time_s']-d['contact_s'],data['native_post_speed_m_s'],label='CG speed after contact')
        ax[5].axhline(.05,color='black',ls=':',label='Settling threshold')
        ax[0].set_title(LABELS[algorithm]+' / '+record['outcome'])
        for axis in ax[:5]:
            for point in d['handovers']:
                if point['event'] in ('blend_start','capture_complete','contact'):
                    axis.axvline(point['time_s']-origin,color='0.6',ls=':',lw=.7)
            axis.set_xlim(0,float(data['native_post_time_s'][-1]-origin))
            axis.set_xlabel('Time since landing guidance start (s)')
        ax[5].set_xlabel('Time since first contact (s)')
        for axis,label in zip(ax,('CG height (m)','Vertical velocity (m/s)','Thrust (kN)','Angle (deg)',
                                  'Weight / plan accepted','Deck-relative speed (m/s)')):
            axis.set_ylabel(label)
            axis.legend()
    # Common physical axes are essential for interpreting a pair.
    for row in axes:
        limits=[a.get_ylim() for a in row]
        xlimits=[a.get_xlim() for a in row]
        for a in row:
            a.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
            a.set_xlim(min(v[0] for v in xlimits),max(v[1] for v in xlimits))
    fig.suptitle(title+' — transitions and first contact shown by vertical dotted lines')
    fig.savefig(path,dpi=135)
    plt.close(fig)


def plot_overview(records,deltas,output):
    for suite in sorted({r['suite'] for r in records}):
        selected=[r for r in records if r['suite']==suite]
        cases=sorted({r['case'] for r in selected})
        fig,axes=plt.subplots(3,1,figsize=(12,8),layout='constrained')
        for offset,algorithm in zip((-.18,.18),COLOURS):
            rows=[next((r for r in selected if r['case']==c and r['algorithm']==algorithm),None) for c in cases]
            x=np.arange(len(cases))+offset
            for ax,key,label in zip(axes,('horizontal_position_error_m','horizontal_velocity_error_m_s','vertical_velocity_error_m_s'),
                                    ('Horizontal position (m)','Horizontal velocity error (m/s)','Vertical velocity error (m/s)')):
                ax.bar(x,[r['terminal'][key] if r is not None else np.nan for r in rows],width=.34,color=COLOURS[algorithm],label=LABELS[algorithm])
                ax.set_ylabel(label)
        for ax,limit in zip(axes,(5,1,.5)):
            ax.axhline(limit,color='black',ls=':',label='Tolerance')
            ax.set_xticks(range(len(cases)),cases,rotation=30,ha='right')
            ax.legend()
        fig.suptitle(suite+' / all saved flights, including failed cases')
        fig.savefig(output/(suite+'_terminal_comparison.png'),dpi=140)
        plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained')
    names=[d['suite']+'/'+d['case'] for d in deltas]
    colours=['#1B7F4B' if d['both_pass'] else '#7F7F7F' for d in deltas]
    for ax,key,label in zip(axes,('main_propellant_kg','effort_m2_s3'),('Propellant difference (kg)','Effort difference (m²/s³)')):
        ax.bar(range(len(deltas)),[d['pdg_minus_zemzev_'+key] for d in deltas],color=colours)
        ax.axhline(0,color='black',lw=.7)
        ax.set_ylabel(label)
        ax.set_xticks(range(len(names)),names,rotation=50,ha='right')
    fig.suptitle('PDG minus ZEM/ZEV — green: both pass, gray: at least one fails')
    fig.savefig(output/'paired_cost_differences.png',dpi=140)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--common',type=Path,default=Path('build/metrics'))
    parser.add_argument('--output',type=Path,default=Path('build/performance'))
    parser.add_argument('--report',type=Path,help='Report destination; defaults to OUTPUT/REPORT.md')
    parser.add_argument('--point-mass',action='append',default=[],help='LABEL=path/to/comparison.json, repeatable')
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args(argv)
    sources=[tuple(value.split('=',1)) for value in args.point_mass]
    return generate_performance(args.common,args.output,sources,args.report,args.no_plots)


def generate_performance(common,output,point_mass_sources=(),report_path=None,no_plots=False):
    common,output=Path(common),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=read_json(common/'comparison.json')['results']
    groups=defaultdict(dict)
    issues=[]
    measured=[]
    for record in records:
        record['failed_checks']=failed_checks(record)
        if record.get('data_status')!='complete' or record.get('terminal') is None:
            record['evidence_status']='unavailable'
            continue
        try:
            diagnostic,data=read_evidence(record,common)
            record.update(diagnostic=diagnostic,evidence_status='complete')
            measured.append(record)
            groups[(record['suite'],record['case'])][record['algorithm']]=(record,data)
        except Exception as error:
            record['evidence_status']='processing_error'
            issues.append({'suite':record['suite'],'case':record['case'],'algorithm':record['algorithm'],
                           'stage':'read_evidence','error':type(error).__name__+': '+str(error)})
    deltas,pair_status,figures=[],[],[]
    for (suite,case),pair in sorted(groups.items()):
        if set(pair)!=set(COLOURS):
            pair_status.append({'suite':suite,'case':case,'status':'unpaired','algorithms':list(pair)})
        else:
            z,p=pair['zemzev'],pair['pdg']
            try:
                deltas.append(paired_delta(z[0],p[0],z[1]['h'],p[1]['h']))
                pair_status.append({'suite':suite,'case':case,'status':'matched'})
            except Exception as error:
                issue={'suite':suite,'case':case,'stage':'pair_check','error':str(error)}
                issues.append(issue)
                pair_status.append(dict(issue,status='rejected'))
        if not no_plots:
            name=suite+'_'+case+'_evidence.png'
            try:
                plot_evidence(pair,output/name,suite+' / '+case)
                figures.append(name)
            except Exception as error:
                issues.append({'suite':suite,'case':case,'stage':'plot','error':str(error)})
                plt.close('all')
    aggregates=aggregate(measured)
    solver_rows=[{'suite':r['suite'],'case':r['case'],**r['diagnostic']['solver'],
                  'terminal_pass':r['assessment']['terminal_pass'],'pass':r['assessment']['pass'],
                  'outcome':r['outcome'],'failed_checks':r['failed_checks']}
                 for r in measured if r['algorithm']=='pdg']
    point_mass=[]
    point_mass_figures=[]
    for suite,path in point_mass_sources:
        try:
            rows=read_json(path)['records']
            for row in rows:
                point_mass.append({'suite':suite,**row})
            if not no_plots and rows:
                from .project3_compare import plot_comparison
                histories={}
                for row in rows:
                    cases=histories.setdefault(row['case'],{})
                    history=None
                    if row.get('history_file'):
                        with np.load(Path(path).parent/row['history_file']) as saved:
                            history={'t':saved['t'],'x':saved['x'],'acceleration':saved['acceleration'],
                                     'held':row['algorithm']=='pdg'}
                    cases[row['algorithm']]=history
                name=suite+'_point_mass.png'
                plot_comparison(histories,output/name)
                point_mass_figures.append(name)
        except Exception as error:
            issues.append({'suite':suite,'stage':'point_mass_input','error':str(error)})
    from .project3_provenance import TIMING_SCOPE
    result={'flight_count':len(records),'measured_flight_count':len(measured),'pair_count':len(deltas),
            'pair_status':pair_status,'aggregate':aggregates,'records':records,'paired_deltas':deltas,
            'solver_vs_flight':solver_rows,'point_mass':point_mass,'point_mass_figures':point_mass_figures,
            'evidence_figures':figures,'issues':issues,
            'source_common_metrics':str(common/'comparison.json'),'timing_scope':TIMING_SCOPE,
            'scope':'Selected fixed conditions; reused seeds may occur; counts are not independent Monte Carlo probabilities.',
            'inference_limit':'Logged associations support failure mechanisms; no new ablation establishes a unique causal contribution.'}
    (output/'performance.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    write_csv(output/'aggregate.csv',aggregates)
    write_csv(output/'paired_deltas.csv',deltas)
    write_csv(output/'solver_vs_flight.csv',solver_rows)
    write_csv(output/'flight_comparison.csv',[
        {'suite':r['suite'],'case':r['case'],'algorithm':r['algorithm'],'outcome':r['outcome'],
         'data_status':r['data_status'],'evidence_status':r['evidence_status'],
         'pass':r['assessment']['pass'],'terminal_pass':r['assessment'].get('terminal_pass'),
         'failed_checks':r['failed_checks'],'terminal':r.get('terminal'),'fuel':r.get('fuel'),'cost':r.get('cost'),
         'timing':r.get('timing'),'constraints':r.get('constraints')} for r in records])
    write_csv(output/'diagnostics.csv',[{'suite':r['suite'],'case':r['case'],'algorithm':r['algorithm'],
                                       **{k:v for k,v in r['diagnostic'].items() if k not in ('config','handovers')}} for r in measured])
    write_csv(output/'handover_evidence.csv',[{'suite':r['suite'],'case':r['case'],'algorithm':r['algorithm'],**h}
                                            for r in measured for h in r['diagnostic']['handovers']])
    write_csv(output/'point_mass_comparison.csv',point_mass)
    if not no_plots and measured:
        plot_overview(measured,deltas,output)
    report_path=Path(report_path) if report_path else output/'REPORT.md'
    report_path.parent.mkdir(parents=True,exist_ok=True)
    write_portable_report(result,report_path,output)
    return result


def write_portable_report(result,path,output):
    import os
    relative=Path(os.path.relpath(output,path.parent)).as_posix()
    def link(name):
        return relative+'/'+name
    lines=['# Project 3 comparison','',
           f"Requested flight records: {result['flight_count']}; diagnostic records: {result['measured_flight_count']}; matched pairs: {result['pair_count']}.",'',
           'Missing inputs, corrupt data and execution errors are recorded separately from completed physical failures.',
           'Case sets and repeated seeds are not independent Monte Carlo probabilities.','',
           '| Suite | Algorithm | Requested | Completed | Unavailable | All criteria passed | Physical/terminal failures |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for suite in sorted({r['suite'] for r in result['records']}):
        for algorithm in COLOURS:
            rows=[r for r in result['records'] if r['suite']==suite and r['algorithm']==algorithm]
            completed=[r for r in rows if r['data_status'] in ('complete','no_landing_guidance')]
            passed=sum(r['assessment']['pass'] for r in completed)
            lines.append(f'| {suite} | {algorithm} | {len(rows)} | {len(completed)} | {len(rows)-len(completed)} | {passed} | {len(completed)-passed} |')
    lines+=['','## Point-mass cases','',
            '| Suite | Case | Algorithm | Execution | Guidance status | Pass | Position error (m) | Velocity error (m/s) | Effort (m²/s³) |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in result['point_mass']:
        cells=[row.get(k) for k in ('suite','case','algorithm','execution_status','guidance_status','pass','position_error_m','velocity_error_m_s','control_effort_m2_s3')]
        lines.append('| '+' | '.join('Not available' if v is None else str(v) for v in cells)+' |')
    lines+=['','## Timing interpretation','',
            'Guidance runs synchronously at a fixed simulation instant. Solver budget checks are cooperative; over-budget results are rejected after measurement. There is no hard wall-clock preemption. Computation delay does not advance vehicle dynamics, and missed control deadlines are not simulated. Timing data do not establish a flight-computer realtime guarantee.','',
            '## Provenance','',
            'The campaign and analysis manifests identify source snapshots, settings, input checksums and runtime environments. A legacy result without an original execution manifest has unknown historical code provenance. Current postprocessor hashes must not be presented as its original simulation version.','',
            '## Files','']
    for name in ('performance.json','aggregate.csv','flight_comparison.csv','paired_deltas.csv','solver_vs_flight.csv','diagnostics.csv','handover_evidence.csv','point_mass_comparison.csv'):
        lines.append(f'- [{name}]({link(name)})')
    for name in result['evidence_figures']:
        lines.append(f'- [{name}]({link(name)})')
    for name in result['point_mass_figures']:
        lines.append(f'- [{name}]({link(name)})')
    lines+=['','## Processing issues','',*['- '+json.dumps(issue,ensure_ascii=False) for issue in result['issues']]]
    path.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
