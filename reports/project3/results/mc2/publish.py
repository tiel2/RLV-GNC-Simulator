"""Publish completed MC-2 results and matched comparisons with MC-1.

From simulator/:
 .venv/bin/python ../reports/project3/results/mc2/publish.py build/mc2_100_prepared_20261204
"""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.stats import norm


def read(p):return json.loads(p.read_text())

def write_csv(p,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def wilson(k,n):
    z=float(norm.ppf(.975));p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(c-h),float(c+h)]

def stats(values):
    a=np.array([v for v in values if v is not None],dtype=float)
    if not len(a):return {'n':0}
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),std=float(a.std(ddof=1)) if len(a)>1 else None,
                min=float(a.min()),max=float(a.max()),p05=float(np.percentile(a,5)),p95=float(np.percentile(a,95)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--mc1',type=Path,default=Path(__file__).resolve().parents[1]/'mc1')
    ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();root=args.campaign.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    campaign=read(root/'campaign.json');analysis=root/campaign['latest_analysis'];integrity=read(analysis/'analysis_manifest.json')
    assert campaign['status']=='completed' and integrity['error_count']==0
    source=list(csv.DictReader((analysis/'performance/flight_comparison.csv').open()))
    assert len(source)==200
    samples={r['sensor_seed']:r for r in read(root/'samples.json')}
    assert set(samples)==set(range(1000,1100))
    baseline=list(csv.DictReader((args.mc1/'flights.csv').open()))
    old={(int(r['seed']),r['algorithm']):r for r in baseline}
    assert len(old)==200
    keys=['terminal_horizontal_position_error_m','terminal_vertical_position_error_m',
          'terminal_horizontal_velocity_error_m_s','terminal_vertical_velocity_error_m_s','sink_speed_m_s',
          'fuel_main_propellant_used_kg','fuel_rcs_used_during_mission_kg','timing_guidance_max_ms']
    flights=[];pairs={};audit=[];deltas=[]
    for r in source:
        seed=int(r['case'].removeprefix('seed_'));law=r['algorithm'];folder=root/'runs/mc2'/r['case']/law
        saved=read(folder/'flight_summary.json');inp=read(folder/'input_audit.json');job=read(folder/'job.json')['job']
        assert inp['position_velocity_source']=='Project2_filter'
        assert inp['engine_factors_truth']==samples[seed]['engine_thrust']
        assert inp['engine_factors_onboard']==[1.0]*9
        assert job['resolved_config']['dispersions']=={'engine_thrust':samples[seed]['engine_thrust']}
        assert saved['assessment']['terminal_pass']==(r['terminal_pass']=='True')
        row=dict(seed=seed,algorithm=law,outcome=r['outcome'],landing=saved.get('landing'),
                 terminal_pass=r['terminal_pass']=='True',overall_pass=r['pass']=='True',failed_checks=r['failed_checks'],
                 central_engine_factor=samples[seed]['engine_thrust'][0],
                 pdg_attempts=saved.get('pdg_attempts'),pdg_accepted_plans=saved.get('pdg_accepted_plans'),
                 guidance_over_budget_calls=int(r['timing_guidance_over_budget_calls']) if r.get('timing_guidance_over_budget_calls') else 0)
        for k in keys:row[k]=float(r[k]) if r.get(k) else None
        if r.get('terminal_velocity_error_enu_m_s'):
            row['sink_speed_m_s']=-(json.loads(r['terminal_target_velocity_enu_m_s'])[2]+json.loads(r['terminal_velocity_error_enu_m_s'])[2])
            assert abs(row['sink_speed_m_s']-saved['v_sink'])<1e-8
        pairs.setdefault(seed,{})[law]=(r,inp)
        flights.append(row)
        b=old[(seed,law)]
        change=dict(seed=seed,algorithm=law,central_engine_factor=row['central_engine_factor'],
                    mc1_pass=b['overall_pass']=='True',mc2_pass=row['overall_pass'],
                    mc1_terminal_pass=b['terminal_pass']=='True',mc2_terminal_pass=row['terminal_pass'],
                    mc1_sink=float(b['sink_speed_m_s']) if b['sink_speed_m_s'] else None,
                    mc2_sink=row['sink_speed_m_s'])
        for k in keys:
            change['delta_'+k]=row[k]-float(b[k]) if row[k] is not None and b.get(k) else None
        deltas.append(change)
    for seed,pair in sorted(pairs.items()):
        assert set(pair)=={'zemzev','pdg'}
        a=pair['zemzev'][1]['snapshots'].get('landing_start');b=pair['pdg'][1]['snapshots'].get('landing_start')
        difference=None
        if a is not None and b is not None:
            difference=max(float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k])))) for k in a)
            assert difference<=1e-8,(seed,difference)
        audit.append(dict(seed=seed,landing_inputs_available=a is not None and b is not None,
                          max_landing_input_difference=difference,zemzev_pass=pair['zemzev'][0]['pass']=='True',pdg_pass=pair['pdg'][0]['pass']=='True'))
    summary=dict(experiment='MC-2',mission='saocom1a',seeds=[1000,1099],samples_per_algorithm=100,
                 distribution=campaign['selection'],campaign_id=campaign['campaign_id'],
                 source_sha256=campaign['source']['sha256'],source_git_revision=campaign['source'].get('git_revision'),
                 mc1_comparison=campaign['mc1_comparison'],integrity_errors=integrity['error_count'],
                 matched_input_pairs=sum(r['landing_inputs_available'] for r in audit),
                 scope='Same sensor seeds as MC-1 plus nine independent N(1,0.01^2) truth thrust multipliers, fixed through the full flight. Unlimited RCS; legacy capture; SLSQP. Host timings do not advance plant time.',
                 algorithms={})
    aggregate=[]
    for law in ['zemzev','pdg']:
        a=[r for r in flights if r['algorithm']==law];ds=[r for r in deltas if r['algorithm']==law];contact=[r for r in a if r['sink_speed_m_s'] is not None]
        s=dict(total=len(a),terminal_passes=sum(r['terminal_pass'] for r in a),overall_passes=sum(r['overall_pass'] for r in a),
               outcomes=dict(Counter(r['outcome'] for r in a)),landing_verdicts=dict(Counter(str(r['landing']) for r in a)),
               failed_checks=dict(Counter(k for r in a for k in json.loads(r['failed_checks']))),
               contact_speed_counts=dict(too_slow=sum(r['sink_speed_m_s']<1 for r in contact),within_band=sum(1<=r['sink_speed_m_s']<=2 for r in contact),too_fast=sum(r['sink_speed_m_s']>2 for r in contact),no_contact=100-len(contact)),
               statistics={k:stats([r[k] for r in a]) for k in keys},
               mc1_to_mc2_transitions=dict(Counter(f"{int(r['mc1_pass'])}->{int(r['mc2_pass'])}" for r in ds)),
               mc1_to_mc2_terminal_transitions=dict(Counter(f"{int(r['mc1_terminal_pass'])}->{int(r['mc2_terminal_pass'])}" for r in ds)),
               paired_delta_statistics={k:stats([r['delta_'+k] for r in ds]) for k in keys})
        s['pdg_attempts']=sum(r['pdg_attempts'] or 0 for r in a)
        s['pdg_accepted_plans']=sum(r['pdg_accepted_plans'] or 0 for r in a)
        s['guidance_over_budget_calls']=sum(r['guidance_over_budget_calls'] for r in a)
        s['overall_wilson95']=wilson(s['overall_passes'],100);s['terminal_wilson95']=wilson(s['terminal_passes'],100)
        summary['algorithms'][law]=s
        aggregate.append(dict(algorithm=law,n=100,mc1_passes=sum(r['mc1_pass'] for r in ds),mc2_terminal_passes=s['terminal_passes'],mc2_overall_passes=s['overall_passes'],ci95_low=s['overall_wilson95'][0],ci95_high=s['overall_wilson95'][1],failed_checks=json.dumps(s['failed_checks'])))
    summary['paired_outcomes']=dict(Counter(f"Z={int(r['zemzev_pass'])},P={int(r['pdg_pass'])}" for r in audit))
    write_csv(out/'flights.csv',sorted(flights,key=lambda r:(r['seed'],r['algorithm'])))
    write_csv(out/'summary.csv',aggregate);write_csv(out/'paired_results.csv',audit);write_csv(out/'mc1_comparison.csv',deltas)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name in ['samples.json','samples.csv','preparation_summary.json']:shutil.copyfile(root/name,out/name)
    shutil.copyfile(analysis/'analysis_manifest.json',out/'analysis_manifest.json')
    plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={'zemzev':'#2563a6','pdg':'#c66a17'};labels={'zemzev':'ZEM/ZEV','pdg':'PDG'}
    fig,axs=plt.subplots(2,2,figsize=(9,6.5),layout='constrained')
    plots=[(keys[0],'Horizontal position error (m)',5),(keys[2],'Horizontal speed (m/s)',1),('sink_speed_m_s','Downward contact speed (m/s)',None),(keys[-1],'Maximum full guidance call (ms)',20)]
    for ax,(key,label,limit) in zip(axs.flat,plots):
        for law in colors:
            for tag,records,style in [('MC-1',baseline,':'),('MC-2',flights,'-')]:
                vals=np.sort([float(r[key]) for r in records if r['algorithm']==law and r.get(key) is not None and r.get(key)!=''])
                if len(vals):ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',label=f'{labels[law]} {tag}',color=colors[law],ls=style,lw=1.1)
        if limit is not None:ax.axvline(limit,color='.4',ls='--',lw=.8)
        else:ax.axvspan(1,2,color='.5',alpha=.15)
        ax.set(xlabel=label,ylabel='Cumulative fraction',ylim=(0,1.02));ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7);fig.suptitle('MC-2 engine-thrust dispersion: comparison with matched MC-1 seeds')
    fig.savefig(out/'distributions.pdf');fig.savefig(out/'distributions.png',dpi=220)
    comparison,ax2=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,law in zip(ax2,['zemzev','pdg']):
        ds=[r for r in deltas if r['algorithm']==law and r['delta_sink_speed_m_s'] is not None]
        ax.scatter([100*(r['central_engine_factor']-1) for r in ds],[r['delta_sink_speed_m_s'] for r in ds],s=16,color=colors[law])
        ax.axhline(0,color='.4',ls=':',lw=1);ax.set(title=labels[law],xlabel='Central-engine thrust deviation (%)',ylabel='Contact-speed change: MC-2 minus MC-1 (m/s)');ax.grid(alpha=.2)
    comparison.savefig(out/'paired_thrust_effect.pdf');comparison.savefig(out/'paired_thrust_effect.png',dpi=220)
    with PdfPages(out/'MC2_results.pdf') as pdf:
        overview=plt.figure(figsize=(10,7));ax=overview.add_subplot();ax.axis('off')
        lines=['MC-2: engine-thrust dispersion on matched MC-1 sensor seeds','',
               'SAOCOM-1A; 100 seeds (1000-1099), two methods; 200 full flights.',
               'Nine independent N(1, 0.01^2) factors, fixed per flight; sensor settings unchanged.','']
        for law,s in summary['algorithms'].items():
            lo,hi=s['overall_wilson95'];lines.extend([f"{labels[law]}: terminal {s['terminal_passes']}/100; overall {s['overall_passes']}/100",f'Overall pass proportion, Wilson 95% CI: {lo:.1%} to {hi:.1%}',f"Physical outcomes: {s['outcomes']}",f"Failed checks: {s['failed_checks']}",f"MC-1 -> MC-2 pass transitions: {s['mc1_to_mc2_transitions']}",''])
        lines.extend(['Pass rates apply only to the modeled uncertainties and fixed configuration.',
                      'Same seed does not imply the same landing-entry state across MC-1 and MC-2.',
                      'Host timing affects plan acceptance; computation delay is not modeled in plant time.'])
        ax.text(.02,.97,'\n'.join(lines),va='top',fontsize=11,linespacing=1.4)
        pdf.savefig(overview);pdf.savefig(fig);pdf.savefig(comparison);plt.close(overview)
    plt.close(fig);plt.close(comparison)
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk not in ['statistics','paired_delta_statistics']} for k,v in summary['algorithms'].items()},indent=2))

if __name__=='__main__':main()
