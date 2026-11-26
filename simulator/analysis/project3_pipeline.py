"""Common Project 3 execution, postprocessing and provenance entry points."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid

import numpy as np

from .project3 import PROBLEM
from .project3_provenance import (ROOT, TIMING_SCOPE, environment, inventory, object_hash,
                                  original_provenance, sha256, snapshot, source_identity,
                                  utc_now, write_json)

SUITES={'baseline':('3dof','comparison_cases'),'initial':('3dof','uncertainty_point_mass_cases'),
        'sensitivity':('6dof','flight_verification_cases'),'uncertainty':('6dof','uncertainty_flight_cases')}
ALGORITHMS=('zemzev','pdg')


def read_json(path):
    return json.loads(Path(path).read_text())


def json_value(value):
    return value.tolist() if isinstance(value,np.ndarray) else value


def resolve_jobs(suites=None,model='both',cases=None,algorithms=ALGORITHMS,seed=None,overrides=None):
    suites=list(SUITES) if suites==['all'] else suites or (['sensitivity'] if model=='6dof' else ['baseline'])
    if len(set(suites))!=len(suites) or any(s not in SUITES for s in suites):
        raise ValueError('unknown or repeated suite')
    if len(set(algorithms))!=len(algorithms):
        raise ValueError('repeated algorithm')
    selected=[]
    matched=set()
    for suite in suites:
        kind,key=SUITES[suite]
        if model!='both' and kind!=model:
            continue
        for specification in PROBLEM[key]:
            case=json.loads(json.dumps(specification))
            name=case['name']
            if cases and name not in cases:
                continue
            matched.add(name)
            for algorithm in algorithms:
                job={'suite':suite,'case':name,'model':kind,'algorithm':algorithm,
                     'case_spec':case,'seed':seed if seed is not None else case.get('seed',0)}
                if kind=='6dof':
                    from f9sim.sim import Config
                    sparse=dict(PROBLEM['flight']['config'],**case['config'])
                    sparse.update(overrides or {})
                    sparse['guidance']=algorithm
                    job.update(mission=case['mission'],resolved_config=vars(Config(**sparse)))
                    job['case_spec'].update(seed=job['seed'],config=sparse)
                else:
                    from f9sim.guidance import GuidanceInput
                    from .project3 import TARGET_SINK_M_S
                    m=PROBLEM['point_mass']
                    state=case.get('initial_state',m['initial_position_enu_m']+m['initial_velocity_enu_m_s'])
                    inputs=GuidanceInput(0,case.get('terminal_time_s',m['terminal_time_s']),m['mass_kg'],
                        state[:3],state[3:],m['target_position_enu_m'],[0,0,-TARGET_SINK_M_S],
                        m['gravity_enu_m_s2'],m['mass_kg']*case.get('thrust_accel_min_m_s2',m['thrust_accel_min_m_s2']),
                        m['mass_kg']*case.get('thrust_accel_max_m_s2',m['thrust_accel_max_m_s2']),
                        np.radians(m['tilt_max_deg']),.05)
                    job['guidance_input']={k:json_value(v) for k,v in asdict(inputs).items()}
                    job['seed_role']='deterministic_point_mass_no_random_draws'
                selected.append(job)
    if cases and set(cases)-matched:
        raise ValueError('unknown cases in selected model/suites: '+', '.join(sorted(set(cases)-matched)))
    if not selected:
        raise ValueError('no selected jobs')
    if overrides and not any(job['model']=='6dof' for job in selected):
        raise ValueError('--config-json applies to 6DOF jobs; none were selected')
    return selected


def new_output(path):
    path=Path(path).resolve()
    if path.exists() and not path.is_dir():
        raise ValueError('output must be a directory')
    if path.exists() and any(path.iterdir()):
        raise FileExistsError('output must be new or empty; use postprocess --campaign for existing runs: '+str(path))
    path.mkdir(parents=True,exist_ok=True)
    return path


def start_campaign(output,mode,selection):
    identity=snapshot(output)
    campaign={'schema_version':1,'campaign_id':uuid.uuid4().hex,'created_utc':utc_now(),
              'mode':mode,'status':'preparing','selection':selection,'source':identity,
              'environment':environment(),'timing_scope':TIMING_SCOPE,'jobs':[],'analysis_passes':[]}
    (output/'requirements.lock.txt').write_text('\n'.join(
        name+'=='+version for name,version in campaign['environment']['packages'].items())+'\n')
    write_json(output/'campaign.json',campaign)
    return campaign


def worker(spec_path,cpu=None):
    spec_path=Path(spec_path)
    spec=read_json(spec_path)
    folder=spec_path.parent
    if cpu is not None and hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,{cpu})
    current=source_identity()
    manifest={'schema_version':1,'original_code_status':'recorded_at_execution',
              'source_sha256':current['sha256'],'resolved_settings':spec['job'],
              'settings_sha256':object_hash(spec['job']),'environment':environment(),
              'timing_scope':TIMING_SCOPE,'started_utc':utc_now(),'execution_status':'running'}
    write_json(folder/'run_manifest.json',manifest)
    try:
        if current['sha256']!=spec['source_sha256']:
            raise RuntimeError('source files changed after campaign snapshot')
        job=spec['job']
        if job['model']=='6dof':
            from .project3_flight_verify import run_worker
            run_worker(job['case'],job['algorithm'],folder,cpu,[job['case_spec']])
            summary=read_json(folder/'flight_summary.json')
            manifest.update(assessment_pass=summary['assessment']['pass'],
                            physical_outcome=summary['outcome'],landing=summary.get('landing'))
            raw=read_json(folder/'input_audit.json')
            state=raw['snapshots'].get('landing_start')
            if state is not None:
                from .project3_uncertainty import frozen_input_check
                solver = job['resolved_config'].get('pdg_solver', 'slsqp')
                write_json(folder/'offline_input_check.json',{'frozen_input_check':frozen_input_check(state, solver=solver),
                    'budget_s':PROBLEM['uncertainty_design']['frozen_input_audit_budget_s'],
                    'scope':'offline backend audit after flight; excluded from flight timing'})
        else:
            from f9sim.guidance import GuidanceInput
            from .project3_compare import run_case
            write_json(folder/'settings.json',{'job':job,'problem':PROBLEM})
            row,_=run_case(job['case'],job['algorithm'],GuidanceInput(**job['guidance_input']),folder)
            row['execution_status']='completed'
            write_json(folder/'point_mass_metrics.json',row)
            manifest.update(assessment_pass=row['pass'],guidance_status=row['guidance_status'])
        manifest['execution_status']='completed'
        return_code=0
    except Exception as error:
        manifest.update(execution_status='execution_error',error=type(error).__name__+': '+str(error),
                        traceback=traceback.format_exc())
        return_code=1
    manifest.update(finished_utc=utc_now(),artifacts=inventory(folder))
    write_json(folder/'run_manifest.json',manifest)
    return return_code


def execute_jobs(output,campaign,jobs,workers=1):
    cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [None]
    workers=min(workers,len(cpus))
    groups=defaultdict(list)
    for job in jobs:
        folder=output/'runs'/job['suite']/job['case']/job['algorithm']
        folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'job.json',{'job':job,'source_sha256':campaign['source']['sha256']})
        entry={**job,'folder':str(folder.relative_to(output)),'execution_status':'queued'}
        campaign['jobs'].append(entry)
        groups[(job['suite'],job['case'])].append(entry)
    campaign['status']='running'
    write_json(output/'campaign.json',campaign)
    # Assign each pair to one lane/CPU and execute its algorithms sequentially.
    lanes=[[] for _ in range(workers)]
    for i,group in enumerate(groups.values()):
        lanes[i%workers].extend(group)
    def launch_lane(index):
        completed=[]
        for entry in lanes[index]:
            folder=output/entry['folder']
            command=[sys.executable,'-m','analysis.project3_pipeline','--worker',str(folder/'job.json')]
            cpu=cpus[index]
            if cpu is not None:
                command+=['--cpu',str(cpu)]
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (folder/'execution.log').open('w') as stream:
                try:
                    result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    status=read_json(folder/'run_manifest.json') if (folder/'run_manifest.json').exists() else {}
                    if result.returncode or status.get('execution_status')!='completed':
                        status.update(execution_status='execution_error',
                                      error=status.get('error','worker exited without a complete result'),returncode=result.returncode)
                except Exception as error:
                    status={'execution_status':'execution_error','error':str(error)}
            entry.update(execution_status=status['execution_status'],error=status.get('error'),
                         assessment_pass=status.get('assessment_pass'),physical_outcome=status.get('physical_outcome'),
                         original_provenance=original_provenance(folder),artifacts=inventory(folder))
            entry['execution_log_sha256']=sha256(folder/'execution.log')
            completed.append(entry)
            print(entry['suite']+'/'+entry['case']+'/'+entry['algorithm']+': '+entry['execution_status'],flush=True)
        return completed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(launch_lane,i) for i in range(workers)]
        for future in as_completed(futures):
            future.result()
            write_json(output/'campaign.json',campaign)
    campaign.update(status='executions_finished',executions_finished_utc=utc_now())
    write_json(output/'campaign.json',campaign)


def labelled_path(value):
    label,separator,path=value.partition('=')
    if not separator or not label or label in ('.','..') or '/' in label or '\\' in label:
        raise ValueError('expected a safe LABEL=PATH')
    return label,Path(path).resolve()


def import_sources(output,campaign,roots,point_mass_sources,algorithms=ALGORITHMS,cases=None):
    if len({label for label,_ in roots})!=len(roots):
        raise ValueError('duplicate flight suite labels')
    matched=set()
    for suite,root in roots:
        if not root.is_dir():
            campaign.setdefault('input_errors',[]).append({'suite':suite,'error':'source root missing','path':str(root)})
            continue
        folders=[p for p in sorted(root.iterdir()) if p.is_dir() and any((p/a).is_dir() for a in ALGORITHMS)]
        if not folders:
            campaign.setdefault('input_errors',[]).append({'suite':suite,'error':'no case directories','path':str(root)})
        for folder in folders:
            if cases and folder.name not in cases:
                continue
            matched.add(folder.name)
            for algorithm in algorithms:
                source=folder/algorithm
                provenance=original_provenance(source)
                if provenance.get('original_manifest_error'):
                    campaign.setdefault('input_errors',[]).append({'suite':suite,'case':folder.name,
                        'algorithm':algorithm,'error':provenance['original_manifest_error']})
                # A legacy input is assessed from its artifacts without inventing
                # an original execution status or original source version.
                execution=provenance.get('execution_status','completed')
                campaign['jobs'].append({'suite':suite,'case':folder.name,'model':'6dof','algorithm':algorithm,
                    'folder':str(source),'external_input':True,'execution_status':execution,
                    'execution_completion_basis':'original_manifest' if provenance['original_code_status']=='recorded_at_execution' else 'artifact_validation_during_postprocessing',
                    'original_provenance':provenance,'artifacts':inventory(source) if source.exists() else {}})
    if cases and set(cases)-matched:
        campaign.setdefault('input_errors',[]).append({'error':'requested cases missing','cases':sorted(set(cases)-matched)})
    campaign['external_point_mass_sources']=[]
    for label,path in point_mass_sources:
        source={'suite':label,'path':str(path),'input_sha256':sha256(path) if path.exists() else None,
                'original_code_status':'unknown','record_ids':[]}
        try:
            source['record_ids']=[{'case':r['case'],'algorithm':r['algorithm']} for r in read_json(path)['records']]
            if not source['record_ids']:
                raise ValueError('point-mass source contains no records')
        except Exception as error:
            campaign.setdefault('input_errors',[]).append({'suite':label,'path':str(path),'error':str(error)})
        campaign['external_point_mass_sources'].append(source)
    write_json(output/'campaign.json',campaign)


def validate_inputs(output,campaign):
    issues=[]
    for entry in campaign['jobs']:
        folder=Path(entry['folder']) if entry.get('external_input') else output/entry['folder']
        for name,expected in entry.get('artifacts',{}).items():
            path=folder/name
            if not path.is_file() or sha256(path)!=expected['sha256']:
                issues.append({'suite':entry['suite'],'case':entry['case'],'algorithm':entry['algorithm'],
                               'artifact':name,'error':'missing_or_changed_since_manifest'})
    for source in campaign.get('external_point_mass_sources',[]):
        path=Path(source['path'])
        if not path.is_file() or sha256(path)!=source['input_sha256']:
            issues.append({'suite':source['suite'],'path':str(path),'error':'missing_or_changed_since_manifest'})
    return issues


def postprocess(output,campaign,no_plots=False):
    from .project3_metrics import generate_metrics
    from .project3_performance import generate_performance,write_csv
    analysis_id=utc_now().replace(':','').replace('+','_')+'_'+uuid.uuid4().hex[:6]
    destination=output/'analysis'/analysis_id
    destination.mkdir(parents=True)
    current=snapshot(destination)
    shutil.copyfile(output/'campaign.json',destination/'input_campaign.json')
    analysis={'schema_version':1,'analysis_id':analysis_id,'started_utc':utc_now(),'status':'running',
              'postprocessor_source_sha256':current['sha256'],'environment':environment(),
              'timing_scope':TIMING_SCOPE,'input_integrity_issues':validate_inputs(output,campaign),
              'original_simulation_source_policy':'Use original run manifests; legacy historical versions remain unknown.',
              'input_campaign_sha256_before_analysis':sha256(output/'campaign.json'),'stage_errors':[]}
    write_json(destination/'analysis_manifest.json',analysis)
    flight_jobs=[]
    point_records=defaultdict(list)
    for entry in campaign['jobs']:
        folder=Path(entry['folder']) if entry.get('external_input') else output/entry['folder']
        if entry['model']=='6dof':
            job=dict(entry,folder=str(folder))
            changed=any(i.get('suite')==entry['suite'] and i.get('case')==entry['case'] and i.get('algorithm')==entry['algorithm'] for i in analysis['input_integrity_issues'])
            if changed:
                job.update(execution_status='input_integrity_error',error='source artifact missing or changed since manifest')
            flight_jobs.append(job)
        else:
            try:
                if entry['execution_status']!='completed':
                    raise RuntimeError(entry.get('error','original execution incomplete'))
                if any(i.get('suite')==entry['suite'] and i.get('case')==entry['case'] and i.get('algorithm')==entry['algorithm'] for i in analysis['input_integrity_issues']):
                    raise RuntimeError('source artifact missing or changed since manifest')
                row=read_json(folder/'point_mass_metrics.json')
                row['original_code_status']=entry.get('original_provenance',{}).get('original_code_status','unknown')
                row['original_source_sha256']=entry.get('original_provenance',{}).get('source_sha256')
                if row.get('history_file'):
                    target=destination/'point_mass'/entry['suite']/row['history_file']
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(folder/row['history_file'],target)
            except Exception as error:
                row={'case':entry['case'],'algorithm':entry['algorithm'],'execution_status':'execution_error',
                     'pass':False,'error':str(error)}
            point_records[entry['suite']].append(row)
    point_sources=[]
    for suite,rows in point_records.items():
        path=destination/'point_mass'/suite/'comparison.json'
        write_json(path,{'records':rows})
        write_csv(path.with_suffix('.csv'),rows)
        point_sources.append((suite,path))
    for source in campaign.get('external_point_mass_sources',[]):
        if any(i.get('path')==source['path'] for i in analysis['input_integrity_issues']):
            path=destination/'point_mass'/source['suite']/'invalid_input.json'
            write_json(path,{'records':[{**r,'execution_status':'input_integrity_error','pass':False,
                'error':'source missing or changed since import'} for r in source['record_ids']]})
            point_sources.append((source['suite'],path))
        else:
            point_sources.append((source['suite'],Path(source['path'])))
    try:
        metrics=generate_metrics([],destination/'metrics',expected=flight_jobs,no_plots=no_plots)
        performance=generate_performance(destination/'metrics',destination/'performance',point_sources,
                                         no_plots=no_plots)
        analysis.update(requested_flights=metrics['flights'],available_flights=metrics['available_flights'],
                        input_processing_errors=metrics['processing_errors'],performance_issues=performance['issues'],
                        point_mass_records=len(performance['point_mass']),matched_pairs=performance['pair_count'],
                        plot_errors=sum(m.get('plot_error') is not None for m in metrics['manifest']))
    except Exception as error:
        analysis['stage_errors'].append({'stage':'metrics_and_performance','error':str(error),'traceback':traceback.format_exc()})
    # Read recorded offline checks; postprocessing never remeasures the solver.
    audits=[]
    for job in flight_jobs:
        folder=Path(job['folder'])
        candidates=[folder/'offline_input_check.json',folder/'uncertainty_audit.json']
        path=next((p for p in candidates if p.exists()),None)
        if job.get('execution_status')=='completed' and path is not None:
            try:
                raw=read_json(path)
                checked=raw.get('frozen_input_check')
                if checked is not None:
                    audits.append({'suite':job['suite'],'case':job['case'],'algorithm':job['algorithm'],
                                   'recorded_audit_source':str(path),**checked})
            except Exception as error:
                analysis['stage_errors'].append({'stage':'frozen_input_audit','folder':job['folder'],'error':str(error)})
    write_json(destination/'input_checks.json',{'frozen_input_audits':audits,
               'budget_s':PROBLEM['uncertainty_design']['frozen_input_audit_budget_s'],
               'scope':'offline backend comparison; not flight runtime timing'})
    errors=(len(analysis['input_integrity_issues'])+len(analysis['stage_errors'])+
            analysis.get('input_processing_errors',0)+len(analysis.get('performance_issues',[]))+
            analysis.get('plot_errors',0)+
            sum(row.get('execution_status')=='execution_error' for rows in point_records.values() for row in rows)+
            len(campaign.get('input_errors',[])))
    analysis.update(status='completed' if errors==0 else 'partial',error_count=errors,finished_utc=utc_now())
    write_json(destination/'analysis_manifest.json',analysis)
    campaign['analysis_passes'].append({'path':str(destination.relative_to(output)),
                                       'status':analysis['status'],'error_count':errors})
    campaign.update(latest_analysis=str(destination.relative_to(output)),status=analysis['status'])
    write_json(output/'campaign.json',campaign)
    write_index(output,campaign)
    return errors


def write_index(output,campaign):
    latest=campaign.get('latest_analysis')
    counts=Counter(j['execution_status'] for j in campaign['jobs'])
    lines=['# Project 3 campaign','',f"Status: {campaign['status']}",'',
           '[Campaign manifest](campaign.json) · [Source identity](source_identity.json)','',
           'Original execution versions are available only when recorded by the original worker. Imported legacy code versions remain unknown.','',
           'Timing measures synchronous host calls; compute delays and missed deadlines do not advance dynamics. There is no hard realtime guarantee.','',
           '| Execution state | Jobs |','| --- | --- |',*[f'| {k} | {v} |' for k,v in counts.items()]]
    if latest:
        lines+=['',f'[Analysis manifest]({latest}/analysis_manifest.json)',
                f'[Common metrics]({latest}/metrics/README.md)',
                f'[Performance report]({latest}/performance/REPORT.md)',
                f'[Frozen input checks]({latest}/input_checks.json)']
    lines+=['','Each new postprocess pass has a separate analysis directory; earlier outputs are preserved.','']
    (output/'README.md').write_text('\n'.join(lines))


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv and argv[0]=='--worker':
        parser=argparse.ArgumentParser()
        parser.add_argument('--worker',type=Path,required=True)
        parser.add_argument('--cpu',type=int)
        args=parser.parse_args(argv)
        return worker(args.worker,args.cpu)
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    run=commands.add_parser('run',help='Execute selected suites in isolated processes')
    run.add_argument('--suite',action='append',choices=(*SUITES,'all'))
    run.add_argument('--model',choices=('3dof','6dof','both'),default='both')
    run.add_argument('--case',action='append')
    run.add_argument('--algorithm',action='append',choices=ALGORITHMS)
    run.add_argument('--seed',type=int)
    run.add_argument('--config-json',type=Path,help='6DOF Config overrides')
    run.add_argument('--workers',type=int,default=1)
    run.add_argument('--output',type=Path,required=True)
    run.add_argument('--no-plots',action='store_true')
    process=commands.add_parser('postprocess',help='Use an existing campaign or import explicitly labelled raw roots')
    process.add_argument('--campaign',type=Path)
    process.add_argument('--source-root',action='append',default=[],help='LABEL=case_root')
    process.add_argument('--point-mass',action='append',default=[],help='LABEL=comparison.json')
    process.add_argument('--output',type=Path)
    process.add_argument('--case',action='append')
    process.add_argument('--algorithm',action='append',choices=ALGORITHMS)
    process.add_argument('--no-plots',action='store_true')
    check=commands.add_parser('check',help='Run the fast regression checks')
    check.add_argument('--output',type=Path,required=True)
    inspect=commands.add_parser('inspect',help='Inspect campaign status and input integrity')
    inspect.add_argument('--campaign',type=Path,required=True)
    replay=commands.add_parser('replay',help='Serve a saved 6DOF flight in the RLV-Sim 3D viewer')
    replay.add_argument('run_dir',type=Path,help='individual run directory containing flight.pkl')
    args=parser.parse_args(argv)
    try:
        if args.command=='run':
            if args.workers<1:
                parser.error('--workers must be positive')
            overrides=read_json(args.config_json) if args.config_json else {}
            jobs=resolve_jobs(args.suite,args.model,args.case,args.algorithm or ALGORITHMS,args.seed,overrides)
            output=new_output(args.output)
            campaign=start_campaign(output,'execute',{'suites':args.suite,'model':args.model,'cases':args.case,
                'algorithms':args.algorithm or ALGORITHMS,'seed_override':args.seed,'config_overrides':overrides})
            execute_jobs(output,campaign,jobs,args.workers)
            errors=postprocess(output,campaign,args.no_plots)
        elif args.command=='postprocess':
            if args.campaign:
                if args.source_root or args.point_mass or args.output or args.case or args.algorithm:
                    parser.error('--campaign reprocesses its recorded selections; import options cannot be combined')
                output=args.campaign.resolve()
                campaign=read_json(output/'campaign.json')
            else:
                if not args.output or not (args.source_root or args.point_mass):
                    parser.error('import requires --output and --source-root or --point-mass')
                roots=[labelled_path(v) for v in args.source_root]
                point_mass=[labelled_path(v) for v in args.point_mass]
                for sources in (roots,point_mass):
                    if len({label for label,_ in sources})!=len(sources):
                        raise ValueError('source labels must be distinct within each model')
                output=new_output(args.output)
                campaign=start_campaign(output,'import',{'roots':[(s,str(p)) for s,p in roots],
                    'point_mass':[(s,str(p)) for s,p in point_mass],'cases':args.case,'algorithms':args.algorithm or ALGORITHMS})
                import_sources(output,campaign,roots,point_mass,args.algorithm or ALGORITHMS,args.case)
            errors=postprocess(output,campaign,args.no_plots)
        elif args.command=='check':
            output=new_output(args.output)
            identity=snapshot(output)
            command=[sys.executable,'-m','unittest','discover','-s','tests','-q']
            with (output/'checks.log').open('w') as stream:
                result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            write_json(output/'check_manifest.json',{'schema_version':1,'source':identity,
                'environment':environment(),'command':command,'returncode':result.returncode,
                'subprocess_thread_environment':{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                'status':'passed' if result.returncode==0 else 'failed','timing_scope':TIMING_SCOPE})
            return 0 if result.returncode==0 else 1
        elif args.command=='replay':
            from .replay_viewer import view_saved_flight

            return view_saved_flight(args.run_dir/'flight.pkl')
        else:
            output=args.campaign.resolve()
            campaign=read_json(output/'campaign.json')
            issues=validate_inputs(output,campaign)
            print(json.dumps({'status':campaign['status'],'jobs':len(campaign['jobs']),
                              'latest_analysis':campaign.get('latest_analysis'),'input_integrity_issues':issues},indent=2))
            return 1 if issues or campaign['status']=='partial' else 0
    except (ValueError,FileExistsError,FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps({'output':str(output),'status':campaign['status'],
                      'jobs':len(campaign['jobs']),'latest_analysis':campaign['latest_analysis'],'errors':errors}))
    return 0 if errors==0 else 1


if __name__=='__main__':
    raise SystemExit(main())
