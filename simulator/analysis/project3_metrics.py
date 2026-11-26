"""Regenerate common metrics and figures from saved paired flight logs.

    OPENBLAS_NUM_THREADS=1 python -m analysis.project3_metrics

The defaults cover the step 8 sensitivity and step 9 uncertainty datasets.
"""
import argparse
import csv
import json
from pathlib import Path
import pickle

import numpy as np

from f9sim.frames import quat_to_dcm
from f9sim.guidance import landing_state
from f9sim.params import P
from f9sim.sim import Config, Simulation
from .common import plt
from .project3 import PROBLEM, evaluate_terminal


def timing_statistics(times, runtimes, budget_s):
    times, runtimes = np.asarray(times, float), np.asarray(runtimes, float)
    if len(times) != len(runtimes) or np.any(~np.isfinite(times)) or np.any(~np.isfinite(runtimes)) or np.any(runtimes < 0):
        raise ValueError('invalid computation-time samples')
    result = {'count':len(runtimes), 'budget_ms':budget_s*1000,'median_rate_hz':None,
              'median_ms':None,'p95_ms':None,'p99_ms':None,'max_ms':None,'total_ms':0.0,
              'over_budget_calls':0,'median_period_s':None,'min_period_s':None,'max_period_s':None}
    if len(runtimes):
        result.update(median_ms=float(np.median(runtimes)*1000),p95_ms=float(np.percentile(runtimes,95)*1000),
                      p99_ms=float(np.percentile(runtimes,99)*1000),max_ms=float(runtimes.max()*1000),
                      total_ms=float(runtimes.sum()*1000),over_budget_calls=int(np.sum(runtimes>budget_s)))
    if len(times)>1:
        intervals=np.diff(times)
        if np.any(intervals<=0):
            raise ValueError('computation-time samples must have increasing timestamps')
        result.update(median_rate_hz=float(1/np.median(intervals)),median_period_s=float(np.median(intervals)),min_period_s=float(intervals.min()),
                      max_period_s=float(intervals.max()))
    return result


def held_integral(times, values, end):
    """Integrate the command actually held until the next control call or endpoint."""
    times, values=np.asarray(times,float),np.asarray(values,float)
    if (len(times)!=len(values) or len(times)==0 or not np.isfinite(end)
            or np.any(~np.isfinite(times)) or np.any(~np.isfinite(values)) or end<times[-1]-1e-9):
        raise ValueError('invalid held history or endpoint')
    dt=np.diff(np.r_[times,max(end,times[-1])])
    if np.any(dt<0):
        raise ValueError('held history must be ordered')
    return float(dt@values)


def margin_statistics(margin, active, times, end, tolerance):
    margin, active=np.asarray(margin,float),np.asarray(active,bool)
    if not np.any(active):
        return {'min_margin':None,'max_violation':None,'violation_time_s':0.0,'bound_time_s':0.0}
    return {'min_margin':float(margin[active].min()),
            'max_violation':max(0.0,float(-margin[active].min())),
            'violation_time_s':held_integral(times,(active&(margin < -tolerance)).astype(float),end),
            'bound_time_s':held_integral(times,(active&(np.abs(margin)<=tolerance)).astype(float),end)}


def load_flight(folder):
    with (folder/'flight.pkl').open('rb') as stream:
        run=pickle.load(stream)
    summary=json.loads((folder/'flight_summary.json').read_text())
    rows=run['guidance_log']
    if not rows:
        return None, {'data_status':'no_landing_guidance','outcome':summary['outcome'],
                      'assessment':{'pass':False},'source_flight':str(folder)}
    replay=json.loads((folder/'replay.json').read_text())
    cfg=run['job']['cfg']
    sim=Simulation(run['job']['key'],Config.from_recorded_flight(cfg),seed=run['job']['seed'])
    sim.fm.set_target(np.asarray(replay['target_ecef_m']))
    t=np.array([row['time_s'] for row in rows])
    x=np.array([row['truth_state_eci'] for row in rows])
    contact=summary['milestones'].get('contact')
    end=summary['contact_s'] if contact is not None else float(run['series']['t'][-1])
    end_state=np.array(contact['truth_state_eci']) if contact is not None else run['series']['x'][-1]
    estimated_p=np.array([row['estimated_cg_position_enu_m'] for row in rows])
    estimated_v=np.array([row['estimated_cg_velocity_enu_m_s'] for row in rows])
    position,velocity=[],[]
    for time,state in zip(t,x):
        p,v=landing_state(sim.earth,time,state[:3],state[3:6],sim.fm.target_ecef,sim.fm.target_enu,*sim._deck(time))
        position.append(p)
        velocity.append(v)
    position,velocity=np.asarray(position),np.asarray(velocity)
    end_p,end_v=landing_state(sim.earth,end,end_state[:3],end_state[3:6],sim.fm.target_ecef,sim.fm.target_enu,*sim._deck(end))
    # Earlier control logs predate the explicit mass field. Reconstruct the same onboard gauge model.
    mass=[]
    target_height=[]
    for row,state in zip(rows,x):
        gas=sim.body.gas_mass(state)
        prop=max(float(state[13])*(1+sim.mass_err),0.0)
        default_mass=sim.mm_fsw.m_dry+prop+gas-sim.mm_fsw.m_gas_initial
        mass.append(row.get('guidance_mass_kg',default_mass))
        target_height.append(sim.mm_fsw.lookup(prop,False,False,gas)[2]-sim.fm.x_pad)
    mass=np.array(mass)
    pressure=np.array([sim.atm_fsw.state(max(height,0.0))[1] for height in estimated_p[:,2]])
    lower=np.array([sim.cluster_fsw.thrust_each(p,sim.cluster_fsw.throttle_min) for p in pressure])
    upper=np.array([sim.cluster_fsw.thrust_each(p,sim.cluster_fsw.throttle_max) for p in pressure])
    acceleration=np.array([row['applied_acceleration_m_s2'] for row in rows])
    planned=np.array([row['planned_acceleration_m_s2'] if row['planned_acceleration_m_s2'] is not None else [np.nan]*3 for row in rows])
    norm=np.linalg.norm(acceleration,axis=1)
    unit=np.divide(acceleration,norm[:,None],out=np.full_like(acceleration,np.nan),where=norm[:,None]>0)
    tilt=np.arctan2(np.linalg.norm(acceleration[:,:2],axis=1),acceleration[:,2])
    active=np.array([row['engines']!='none' for row in rows])
    thrust=np.array([row['commanded_thrust_n'] for row in rows])
    delivered=np.array([row['delivered_thrust_n'] for row in rows])
    throttle=np.array([row['throttle'] for row in rows])
    margins={'thrust_lower_n':thrust-lower,'thrust_upper_n':upper-thrust,
             'tilt_rad':sim.fm.tilt_land-tilt,
             'throttle_lower':throttle-sim.cluster_fsw.throttle_min,
             'throttle_upper':sim.cluster_fsw.throttle_max-throttle}
    tolerances={'thrust_lower_n':1.0,'thrust_upper_n':1.0,'tilt_rad':1e-6,
                'throttle_lower':1e-9,'throttle_upper':1e-9}
    constraints={key:{**margin_statistics(value,active,t,end,tolerances[key]),'tolerance':tolerances[key],
                      'unit':'N' if key.endswith('_n') else 'rad' if key.endswith('_rad') else 'dimensionless'}
                 for key,value in margins.items()}
    saturated=np.array([row['saturated'] and row['engines']!='none' for row in rows])
    time_stats=timing_statistics(t,[row['guidance_time_s'] for row in rows],PROBLEM['guidance_call_budget_ms']/1000)
    events=run.get('pdg_events',[])
    planner_budget=cfg.get('pdg_time_budget_s')
    if planner_budget is None:
        planner_budget=PROBLEM['guidance_call_budget_ms']/1000
    planner_times=np.array([event['time_s'] for event in events])
    planner_cost=np.array([event['diagnostics'].get('postcheck',{}).get('control_effort_m2_s3',np.nan)
                           if event['accepted'] else np.nan for event in events])
    planner_stats=timing_statistics(planner_times,[event['compute_time_s'] for event in events],planner_budget)
    # Only measured solver times count toward the internal solver statistic.
    measured=[event for event in events if event['reported_compute_time_s'] is not None]
    planner_internal=timing_statistics([e['time_s'] for e in measured],[e['reported_compute_time_s'] for e in measured],planner_budget)
    fuel_start=float(x[0,13])
    fuel_contact=float(end_state[13])
    rcs_start=None if sim.body.unlimited_rcs else float(sim.body.gas_mass(x[0]))
    rcs_contact=None if sim.body.unlimited_rcs else float(sim.body.gas_mass(end_state))
    target_v=np.array([0.0,0.0,-summary['target_sink_m_s']])
    terminal=None
    if contact is not None:
        # Rebuild terminal errors from the exact saved contact state, then
        # independently compare them to the original flight summary.
        height=sim.mm.lookup(end_state[13],False,sim.cfg.slosh,sim.body.gas_mass(end_state))[2]-sim.fm.x_pad
        body_up=sim.fm.target_enu @ sim.earth.eci_to_ecef(end) @ quat_to_dcm(end_state[6:10])[:,0]
        position_error=end_p-height*body_up
        velocity_error=end_v-target_v
        if (not np.allclose(position_error,summary['pad_center_enu_m'],rtol=0,atol=1e-6)
                or not np.allclose(end_v,summary['cg_velocity_deck_enu_m_s'],rtol=0,atol=1e-6)):
            raise RuntimeError('contact state disagrees with saved terminal vectors')
        terminal={'time_s':end,'position_reference':'footpad_plane_center_relative_to_target_deck',
                  'velocity_reference':'CG_relative_to_target_deck','target_velocity_enu_m_s':target_v.tolist(),
                  'position_error_enu_m':position_error.tolist(),
                  'velocity_error_enu_m_s':velocity_error.tolist(),'position_error_m':float(np.linalg.norm(position_error)),
                  'horizontal_position_error_m':float(np.linalg.norm(position_error[:2])),
                  'vertical_position_error_m':abs(float(position_error[2])),
                  'velocity_error_m_s':float(np.linalg.norm(velocity_error)),
                  'horizontal_velocity_error_m_s':float(np.linalg.norm(velocity_error[:2])),
                  'vertical_velocity_error_m_s':abs(float(velocity_error[2]))}
        contact_summary=dict(summary,tilt_deg=float(np.degrees(np.arccos(np.clip(body_up[2],-1,1)))),
                             rate_deg=float(np.degrees(np.linalg.norm(end_state[10:13]))),mp_td=float(end_state[13]))
        rescored=evaluate_terminal(position_error,end_v,time_stats['max_ms']/1000,contact_summary)
        if rescored['pass']!=summary['assessment']['pass']:
            raise RuntimeError('common score differs from saved flight result')
        terminal.update(tilt_deg=contact_summary['tilt_deg'],body_rate_deg_s=contact_summary['rate_deg'],
                        reconstruction='exact_contact_state_and_saved_truth_vehicle_model')
    cost=held_integral(t,norm**2,end)
    finite_cost=planner_cost[np.isfinite(planner_cost)]
    objective={'count':len(finite_cost),'first_m2_s3':float(finite_cost[0]) if len(finite_cost) else None,
               'last_m2_s3':float(finite_cost[-1]) if len(finite_cost) else None,
               'min_m2_s3':float(finite_cost.min()) if len(finite_cost) else None,
               'max_m2_s3':float(finite_cost.max()) if len(finite_cost) else None}
    series=run['series']
    # Native float32 timestamps can round a contact/control endpoint by ~15 us.
    diagnostic=(np.asarray(series['guidance_active'],bool)
                &(np.asarray(series['t'])>=t[0]-5e-5)&(np.asarray(series['t'])<=end+5e-5)
                &np.all(np.isfinite(series['guidance_zem']),axis=1)&np.all(np.isfinite(series['guidance_zev']),axis=1))
    gas_nodes=(np.full(len(x)+1, np.nan) if sim.body.unlimited_rcs else
               np.r_[[sim.body.gas_mass(state) for state in x],rcs_contact])
    if sim.body.unlimited_rcs:
        used_nodes=np.r_[x[:,26],end_state[26]]
    else:
        used_nodes=sim.rcs_gas_initial-gas_nodes
    mission_gas_used=summary.get('rcs_gas')
    if mission_gas_used is None:
        mission_gas_used=summary['rcs_gas_initial']-summary['rcs_gas_remaining']
    history={'t_control_s':t,'t_nodes_s':np.r_[t,end],'position_enu_m':np.vstack([position,end_p]),
             'velocity_enu_m_s':np.vstack([velocity,end_v]),'estimated_position_enu_m':estimated_p,
             'estimated_velocity_enu_m_s':estimated_v,'target_cg_height_m':np.asarray(target_height),
             'acceleration_enu_m_s2':acceleration,'planned_acceleration_enu_m_s2':planned,
             'command_direction_enu':unit,'command_tilt_rad':tilt,'command_thrust_n':thrust,'delivered_thrust_n':delivered,
             'thrust_lower_n':lower,'thrust_upper_n':upper,'throttle':throttle,'engine_active':active,
             'mass_estimate_kg':mass,'main_propellant_kg':np.r_[x[:,13],fuel_contact],'rcs_kg':gas_nodes,
             'rcs_used_kg':used_nodes,
             'tilt_upper_rad':np.full(len(t),sim.fm.tilt_land),
             'diagnostic_time_s':np.asarray(series['t'])[diagnostic], 'zem_m':np.asarray(series['guidance_zem'])[diagnostic],
             'zev_m_s':np.asarray(series['guidance_zev'])[diagnostic],
             'guidance_compute_ms':np.array([row['guidance_time_s']*1000 for row in rows]),
             'planner_time_s':planner_times,'planner_compute_ms':np.array([event['compute_time_s']*1000 for event in events]),
             'planner_objective_m2_s3':planner_cost}
    history.update({'margin_'+key:value for key,value in margins.items()})
    metrics={'data_status':'complete','source_flight':str(folder),'outcome':summary['outcome'],'landing':summary['landing'],
             'terminal':terminal,'assessment':rescored if contact is not None else summary['assessment'],
             'evaluation_endpoint':'first_contact' if contact is not None else 'mission_end_without_contact',
             'cost':{'control_effort_m2_s3':cost,'integration':'left_hold_over_all_control_intervals_through_evaluation_endpoint',
                     'planner_objectives':objective,'legacy_sampled_effort_m2_s3':summary.get('guidance_control_effort_m2_s3')},
             'fuel':{'start_time_s':float(t[0]),'end_time_s':end,'main_propellant_used_kg':fuel_start-fuel_contact,
                     'main_propellant_at_landing_start_kg':fuel_start,'rcs_at_landing_start_kg':rcs_start,
                     'main_propellant_at_contact_kg':fuel_contact if contact is not None else None,
                     'main_propellant_at_mission_end_kg':float(series['x'][-1,13]),
                     'rcs_used_during_landing_kg':float(used_nodes[-1]-used_nodes[0]),
                     'rcs_at_contact_kg':rcs_contact if contact is not None else None,
                     'rcs_used_during_mission_kg':mission_gas_used,
                     'legacy_sampled_main_propellant_used_kg':summary.get('landing_propellant_used_kg')},
             'constraints':constraints,'guidance_saturation_time_s':held_integral(t,saturated.astype(float),end),
             'timing':{'guidance':time_stats,'planner':planner_stats,'solver_internal':planner_internal},
             'planner':{'attempts':len(events),'accepted':sum(bool(e['accepted']) for e in events),
                        'rejected':sum(not e['accepted'] for e in events)},
             'sampling':{'configured_control_hz':P('simulation.rate_control'),'configured_planner_hz':P('simulation.rate_guidance'),
                         'configured_native_log_hz':cfg.get('log_rate',10.0),'guidance_timing_source':'every_control_call',
                         'planner_timing_source':'every_attempt_including_failures','zem_zev_source':'native_log_diagnostics',
                         'zem_zev_role':'analytical_feedback' if cfg['guidance']=='zemzev' else 'analytical_reference',
                         'mass_source':'logged_onboard_mass' if 'guidance_mass_kg' in rows[0] else 'reconstructed_onboard_gauge_model'}}
    return history,metrics


COLOURS={'zemzev':'#1F4E79','pdg':'#B8690B'}
LABELS={'zemzev':'ZEM/ZEV','pdg':'PDG'}


def plot_pair(pair, folder, title):
    """Render both methods on identical axes, relative to their landing start."""
    folder.mkdir(parents=True,exist_ok=True)
    figures=[]

    def save(fig,name):
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(folder/(name+'.png'),dpi=140)
        plt.close(fig)
        figures.append(name+'.png')

    def finish(axes):
        for ax in np.asarray(axes).flat:
            ax.legend(loc='best')
        for ax in np.atleast_2d(axes)[-1]:
            ax.set_xlabel('Time since landing guidance start (s)')

    fig=plt.figure(figsize=(7,5))
    ax=fig.add_subplot(111,projection='3d')
    for algorithm,(h,m) in pair.items():
        p=h['position_enu_m']
        ax.plot(*p.T,color=COLOURS[algorithm],label=LABELS[algorithm])
        ax.scatter(*p[-1],color=COLOURS[algorithm],s=20)
    ax.scatter(0,0,0,marker='x',color='black',label='Deck target')
    ax.set(xlabel='E (m)',ylabel='N (m)',zlabel='CG U (m)')
    ax.legend()
    save(fig,'trajectory')

    fig,axes=plt.subplots(3,2,figsize=(9,7),sharex=True)
    for algorithm,(h,m) in pair.items():
        t=h['t_nodes_s']-h['t_control_s'][0]
        for component in range(3):
            for col,key in enumerate(('position_enu_m','velocity_enu_m_s')):
                axes[component,col].plot(t,h[key][:,component],color=COLOURS[algorithm],label=LABELS[algorithm])
        axes[2,0].plot(t[:-1],h['target_cg_height_m'],color=COLOURS[algorithm],ls=':',label=LABELS[algorithm]+' CG target')
    for i,component in enumerate('ENU'):
        axes[i,0].set_ylabel(component+' position (m)')
        axes[i,1].set_ylabel(component+' velocity (m/s)')
        target=next(iter(pair.values()))[1]['assessment']['target_velocity_enu_m_s']
        axes[i,1].axhline(target[i],color='black',ls=':',label='Target')
        if i<2:
            axes[i,0].axhline(0,color='black',ls=':')
    finish(axes)
    save(fig,'position_velocity')

    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    for algorithm,(h,m) in pair.items():
        t=h['t_control_s']-h['t_control_s'][0]
        for i in range(3):
            axes[i].step(t,h['acceleration_enu_m_s2'][:,i],where='post',color=COLOURS[algorithm],label=LABELS[algorithm]+' applied')
            if algorithm=='pdg':
                axes[i].plot(t,h['planned_acceleration_enu_m_s2'][:,i],color=COLOURS[algorithm],ls=':',label='PDG plan')
    for i in range(3):
        axes[i].set_ylabel('ENU'[i]+' thrust accel. (m/s²)')
    finish(axes[:,None])
    save(fig,'acceleration')

    fig,axes=plt.subplots(5,1,figsize=(8,9),sharex=True)
    for algorithm,(h,m) in pair.items():
        t=h['t_control_s']-h['t_control_s'][0]
        color,label=COLOURS[algorithm],LABELS[algorithm]
        axes[0].plot(t,h['command_thrust_n']/1000,color=color,label=label+' command')
        axes[0].plot(t,h['delivered_thrust_n']/1000,color=color,ls='--',label=label+' delivered')
        for key in ('thrust_lower_n','thrust_upper_n'):
            axes[0].plot(t,np.where(h['engine_active'],h[key]/1000,np.nan),color=color,ls=':',alpha=.7)
        for i in range(3):
            axes[i+1].plot(t,h['command_direction_enu'][:,i],color=color,label=label)
        axes[4].plot(t,np.degrees(h['command_tilt_rad']),color=color,label=label)
    axes[0].set_ylabel('Thrust (kN)')
    for i in range(3):
        axes[i+1].set_ylabel('ENU'[i]+' unit direction')
    axes[4].set_ylabel('Command tilt (deg)')
    axes[4].axhline(np.degrees(next(iter(pair.values()))[0]['tilt_upper_rad'][0]),color='black',ls=':',label='Tilt limit')
    finish(axes[:,None])
    save(fig,'thrust_direction')

    fig,axes=plt.subplots(3,2,figsize=(9,7),sharex=True)
    for algorithm,(h,m) in pair.items():
        t=h['diagnostic_time_s']-h['t_control_s'][0]
        for i in range(3):
            for j,key in enumerate(('zem_m','zev_m_s')):
                label=LABELS[algorithm]+(' reference' if algorithm=='pdg' else '')
                axes[i,j].plot(t,h[key][:,i],color=COLOURS[algorithm],label=label)
    for i in range(3):
        axes[i,0].set_ylabel('ENU'[i]+' ZEM (m)')
        axes[i,1].set_ylabel('ENU'[i]+' ZEV (m/s)')
    finish(axes)
    save(fig,'zem_zev')

    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    for algorithm,(h,m) in pair.items():
        t=h['t_control_s']-h['t_control_s'][0]
        for j,(key,scale) in enumerate((('thrust',.001),('tilt',180/np.pi),('throttle',1))):
            names=('margin_tilt_rad',) if key=='tilt' else ('margin_'+key+'_lower'+('_n' if key=='thrust' else ''),'margin_'+key+'_upper'+('_n' if key=='thrust' else ''))
            for k,name in enumerate(names):
                y=np.where(h['engine_active'],h[name]*scale,np.nan)
                axes[j].plot(t,y,color=COLOURS[algorithm],ls='-' if k==0 else '--',label=LABELS[algorithm]+(' lower' if k==0 and key!='tilt' else ' upper'))
    for ax,label in zip(axes,('Thrust margin (kN)','Tilt margin (deg)','Throttle margin')):
        ax.set_ylabel(label)
        ax.axhline(0,color='black',ls=':')
    finish(axes[:,None])
    save(fig,'constraints')

    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    plot_use=any(m['fuel']['rcs_at_landing_start_kg'] is None for h,m in pair.values())
    gas_series='rcs_used_kg' if plot_use else 'rcs_kg'
    gas_label='RCS used (kg)' if plot_use else 'RCS reserve (kg)'
    for algorithm,(h,m) in pair.items():
        t=h['t_nodes_s']-h['t_control_s'][0]
        cost=np.r_[0,np.cumsum(np.diff(h['t_nodes_s'])*np.sum(h['acceleration_enu_m_s2']**2,axis=1))]
        for ax,values in zip(axes,(h['main_propellant_kg'],h[gas_series],cost)):
            ax.plot(t,values,color=COLOURS[algorithm],label=LABELS[algorithm])
    for ax,label in zip(axes,('Main propellant (kg)',gas_label,'Applied effort (m²/s³)')):
        ax.set_ylabel(label)
    finish(axes[:,None])
    save(fig,'fuel_effort')

    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    for algorithm,(h,m) in pair.items():
        color,label=COLOURS[algorithm],LABELS[algorithm]
        origin=h['t_control_s'][0]
        axes[0].plot(h['t_control_s']-origin,h['guidance_compute_ms'],color=color,label=label+' every control call')
        if len(h['planner_time_s']):
            axes[1].plot(h['planner_time_s']-origin,h['planner_compute_ms'],color=color,label=label+' every attempt')
            axes[2].plot(h['planner_time_s']-origin,h['planner_objective_m2_s3'],color=color,label='Remaining-horizon objective')
            axes[1].axhline(m['timing']['planner']['budget_ms'],color='black',ls=':',label='Planner budget')
    axes[0].axhline(PROBLEM['guidance_call_budget_ms'],color='black',ls=':',label='Control-call budget')
    for ax,label in zip(axes,('Guidance call (ms)','Planner attempt (ms)','Plan objective (m²/s³)')):
        ax.set_ylabel(label)
    finish(axes[:,None])
    save(fig,'timing_objective')

    fig,axes=plt.subplots(2,2,figsize=(8,5))
    fields=(('horizontal_position_error_m','horizontal_position_m','Horizontal position error (m)'),
            ('vertical_position_error_m','vertical_position_m','Vertical position error (m)'),
            ('horizontal_velocity_error_m_s','horizontal_velocity_m_s','Horizontal velocity error (m/s)'),
            ('vertical_velocity_error_m_s','vertical_velocity_m_s','Vertical velocity error (m/s)'))
    terminal_pair={a:(h,m) for a,(h,m) in pair.items() if m['terminal'] is not None}
    for ax,(key,limit,label) in zip(axes.flat,fields):
        for i,(algorithm,(h,m)) in enumerate(terminal_pair.items()):
            ax.bar(i,m['terminal'][key],color=COLOURS[algorithm],width=.6)
        ax.set_xticks(range(len(terminal_pair)),[LABELS[a] for a in terminal_pair])
        ax.set_ylabel(label)
        ax.axhline(PROBLEM['terminal_limits'][limit],color='black',ls=':',label='Tolerance')
        ax.legend()
    save(fig,'terminal_errors')
    return figures


def flat_record(suite,case,algorithm,m):
    row={'suite':suite,'case':case,'algorithm':algorithm,'data_status':m['data_status'],
         'outcome':m['outcome'],'pass':m['assessment']['pass']}

    def flatten(prefix,value):
        if isinstance(value,dict):
            for key,child in value.items():
                flatten(prefix+'_'+key if prefix else key,child)
        elif isinstance(value,list):
            for key,child in zip('enu',value):
                flatten(prefix+'_'+key,child)
        else:
            row[prefix]=value
    for key in ('terminal','cost','fuel','constraints','timing','planner','sampling','guidance_saturation_time_s'):
        if key in m:
            flatten(key,m[key])
    return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',action='append',type=Path,help='Root containing case/algorithm/flight.pkl, repeatable')
    parser.add_argument('--output',type=Path,default=Path('build/metrics'))
    parser.add_argument('--case',action='append',help='Only selected case names, repeatable')
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args(argv)
    roots=[(p.name,p) for p in args.input_root] if args.input_root else [
        ('sensitivity',Path('build/sensitivity')),('uncertainty',Path('build/uncertainty/full_flight'))]
    return generate_metrics(roots,args.output,case_names=args.case,no_plots=args.no_plots)


def generate_metrics(roots,output,case_names=None,algorithms=tuple(COLOURS),no_plots=False,expected=None):
    """Keep every requested job, including missing/corrupt inputs and physical failures."""
    output=Path(output)
    if len({label for label,_ in roots})!=len(roots):
        raise ValueError('input roots must have distinct suite labels')
    output.mkdir(parents=True,exist_ok=True)
    requests=[]
    if expected is not None:
        requests=expected
    else:
        for suite,root in roots:
            folders=sorted(p for p in Path(root).iterdir() if p.is_dir()) if Path(root).is_dir() else []
            for folder in folders:
                if case_names and folder.name not in case_names:
                    continue
                for algorithm in algorithms:
                    requests.append({'suite':suite,'case':folder.name,'algorithm':algorithm,'folder':str(folder/algorithm)})
    records,flat,manifest=[],[],[]
    pairs={}
    for job in requests:
        suite,case,algorithm=job['suite'],job['case'],job['algorithm']
        source=Path(job['folder'])
        destination=output/suite/case
        destination.mkdir(parents=True,exist_ok=True)
        try:
            if job.get('execution_status','completed')!='completed':
                metrics={'data_status':'input_integrity_error' if job.get('execution_status')=='input_integrity_error' else 'execution_error','source_flight':str(source),
                         'outcome':None,'assessment':{'pass':False},'error':job.get('error','original execution incomplete')}
                history=None
            else:
                history,metrics=load_flight(source)
        except Exception as error:
            status='input_missing' if isinstance(error,FileNotFoundError) else 'processing_error'
            metrics={'data_status':status,'source_flight':str(source),'outcome':None,
                     'assessment':{'pass':False},'error':type(error).__name__+': '+str(error)}
            history=None
        record={'suite':suite,'case':case,'algorithm':algorithm,**metrics}
        (destination/(algorithm+'_metrics.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        records.append(record)
        flat.append(flat_record(suite,case,algorithm,metrics))
        # Remove stale derived data if this job cannot be processed on a later pass.
        history_path=destination/(algorithm+'_history.npz')
        if history is not None:
            np.savez_compressed(history_path,**history)
            pairs.setdefault((suite,case),{})[algorithm]=(history,metrics)
        else:
            history_path.unlink(missing_ok=True)
        pairs.setdefault((suite,case),{})
    for (suite,case),pair in sorted(pairs.items()):
        destination=output/suite/case
        try:
            figures=plot_pair(pair,destination,suite+' / '+case) if pair and not no_plots else []
            error=None
        except Exception as exception:
            figures=[]
            error=type(exception).__name__+': '+str(exception)
        manifest.append({'suite':suite,'case':case,'algorithms':list(pair),
                         'folder':str(destination),'figures':figures,'plot_error':error})
        print(suite+'/'+case+' processed',flush=True)
    fields=list(dict.fromkeys(key for row in flat for key in row)) or ['suite','case','algorithm','data_status']
    with (output/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    available=[r for r in records if r['data_status'] in ('complete','no_landing_guidance')]
    from .project3_provenance import TIMING_SCOPE
    summary={'flights':len(records),'available_flights':len(available),'pairs':len(manifest),
             'processing_errors':len(records)-len(available),'figures':sum(len(m['figures']) for m in manifest),
             'results':records,'manifest':manifest,'timing_scope':TIMING_SCOPE,
             'notes':['Terminal metrics use first contact, footpad-plane position and deck-relative CG velocity.',
                      'Fuel and applied effort cover every held control interval through first contact.',
                      'Planner objectives overlap in time and must not be summed.',
                      'Engine-off commands are excluded from positive minimum-thrust constraints.',
                      'Delivered thrust is a physical actuator response, not the constrained command.',
                      'ZEM/ZEV diagnostics use native logging and serve as an analytical reference for PDG.',
                      'Timing comes from saved calls; computation delay and missed deadlines do not advance dynamics.',
                      'Missing/corrupt inputs and execution errors are separate from completed physical failures.']}
    summary['counts']={}
    for suite in sorted({r['suite'] for r in records}):
        summary['counts'][suite]={}
        for algorithm in algorithms:
            selected=[r for r in records if r['suite']==suite and r['algorithm']==algorithm]
            completed=[r for r in selected if r['data_status'] in ('complete','no_landing_guidance')]
            summary['counts'][suite][algorithm]={'total':len(selected),'available':len(completed),
                'unavailable':len(selected)-len(completed),'passed':sum(r['assessment']['pass'] for r in completed),
                'terminal_passed':sum(r['assessment'].get('terminal_pass',False) for r in completed)}
    (output/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    index=['# Project 3 common metrics','',
           f"{len(records)} requested flights, {len(available)} available, {summary['processing_errors']} processing errors, {summary['figures']} figures.",'',
           '[Comparison CSV](comparison.csv) · [Complete metrics and figure manifest](comparison.json)','',
           *['- '+note for note in summary['notes']],'',
           'When plotting is enabled, each available case has canonical histories and up to nine shared-axis figures.','',
           '| Case | ZEM/ZEV | PDG | Trajectory | Position/velocity | Terminal errors |',
           '| --- | --- | --- | --- | --- | --- |']
    for item in manifest:
        base=f"{item['suite']}/{item['case']}"
        links=[f'[{a}]({base}/{a}_metrics.json)' if any(r['suite']==item['suite'] and r['case']==item['case'] and r['algorithm']==a for r in records) else 'Not requested' for a in COLOURS]
        plots=[f'[{name}]({base}/{name}.png)' if name+'.png' in item['figures'] else 'Not generated'
               for name in ('trajectory','position_velocity','terminal_errors')]
        index.append('| '+' | '.join([base,*links,*plots])+' |')
    (output/'README.md').write_text('\n'.join(index)+'\n')
    return summary


if __name__=='__main__':
    main()
