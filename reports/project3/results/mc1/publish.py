"""Publish MC-1 tables and figures from an existing, completed campaign.

From simulator/: .venv/bin/python ../reports/project3/results/mc1/publish.py build/mc1_100_20261204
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


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def wilson(k,n):
    z=float(norm.ppf(.975));p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-width),float(center+width)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();root=args.campaign.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    campaign=read(root/'campaign.json');analysis=root/campaign['latest_analysis']
    integrity=read(analysis/'analysis_manifest.json')
    assert campaign['status']=='completed' and integrity['error_count']==0
    source=list(csv.DictReader((analysis/'performance/flight_comparison.csv').open()))
    assert len(source)==200
    flights=[];pairs={};audit=[]
    keys=['terminal_horizontal_position_error_m','terminal_vertical_position_error_m',
          'terminal_horizontal_velocity_error_m_s','terminal_vertical_velocity_error_m_s',
          'sink_speed_m_s','fuel_main_propellant_used_kg','fuel_rcs_used_during_mission_kg',
          'timing_guidance_max_ms']
    for r in source:
        seed=int(r['case'].removeprefix('seed_'));law=r['algorithm']
        folder=root/'runs/mc1'/r['case']/law
        saved=read(folder/'flight_summary.json');inp=read(folder/'input_audit.json')
        assert inp['position_velocity_source']=='Project2_filter'
        assert saved['assessment']['terminal_pass']==(r['terminal_pass']=='True')
        pairs.setdefault(seed,{})[law]=(r,inp)
        row=dict(seed=seed,algorithm=law,outcome=r['outcome'],terminal_pass=r['terminal_pass']=='True',
                 overall_pass=r['pass']=='True',failed_checks=r['failed_checks'])
        for k in keys:
            row[k]=float(r[k]) if r.get(k) else None
        # Physical sink speed is reconstructed from target + signed ENU error.
        row['sink_speed_m_s']=-(json.loads(r['terminal_target_velocity_enu_m_s'])[2]+json.loads(r['terminal_velocity_error_enu_m_s'])[2])
        assert abs(row['sink_speed_m_s']-saved['v_sink']) < 1e-8
        flights.append(row)
    assert set(pairs)==set(range(1000,1100))
    for seed,pair in sorted(pairs.items()):
        assert set(pair)=={'zemzev','pdg'}
        za=pair['zemzev'][1]['snapshots'].get('landing_start')
        pa=pair['pdg'][1]['snapshots'].get('landing_start')
        assert za is not None and pa is not None
        # Frozen input includes estimates, target, vehicle limits and entry time.
        maxdiff=0.
        for k in za:
            maxdiff=max(maxdiff,float(np.max(np.abs(np.asarray(za[k])-np.asarray(pa[k])))))
        assert maxdiff<=1e-8,(seed,maxdiff)
        audit.append(dict(seed=seed,max_landing_input_difference=maxdiff,
                          zemzev_pass=pair['zemzev'][0]['pass']=='True',pdg_pass=pair['pdg'][0]['pass']=='True'))
    summary=dict(experiment='MC-1',mission='saocom1a',seeds=[1000,1099],samples_per_algorithm=100,
                 campaign_id=campaign['campaign_id'],source_sha256=campaign['source']['sha256'],
                 source_git_revision=campaign['source'].get('git_revision'),workers=campaign['selection']['workers'],
                 integrity_errors=integrity['error_count'],matched_input_pairs=len(audit),
                 reproduction='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m analysis.project3_mc1 --output build/mc1_repeat --workers 8',
                 scope='Nominal vehicle/environment; existing sensor and alignment randomness only. Unlimited RCS, legacy vertical control, SLSQP. Host timing does not advance plant time.',algorithms={})
    aggregate=[]
    for law in ['zemzev','pdg']:
        rows=[r for r in flights if r['algorithm']==law]
        s=dict(total=len(rows),terminal_passes=sum(r['terminal_pass'] for r in rows),overall_passes=sum(r['overall_pass'] for r in rows),
               outcomes=dict(Counter(r['outcome'] for r in rows)),failed_checks=dict(Counter(k for r in rows for k in json.loads(r['failed_checks']))),statistics={})
        s['contact_speed_counts']=dict(too_slow=sum(r['sink_speed_m_s']<1 for r in rows),within_band=sum(1<=r['sink_speed_m_s']<=2 for r in rows),too_fast=sum(r['sink_speed_m_s']>2 for r in rows))
        s['overall_wilson95']=wilson(s['overall_passes'],len(rows));s['terminal_wilson95']=wilson(s['terminal_passes'],len(rows))
        for key in keys:
            a=np.asarray([r[key] for r in rows if r[key] is not None])
            assert len(a)==100,(law,key,len(a))
            s['statistics'][key]=dict(n=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)),median=float(np.median(a)),p05=float(np.percentile(a,5)),p95=float(np.percentile(a,95)),min=float(a.min()),max=float(a.max())) if len(a) else {}
        summary['algorithms'][law]=s
        aggregate.append(dict(algorithm=law,n=len(rows),terminal_passes=s['terminal_passes'],overall_passes=s['overall_passes'],ci95_low=s['overall_wilson95'][0],ci95_high=s['overall_wilson95'][1],failed_checks=json.dumps(s['failed_checks'])))
    summary['paired_outcomes']=dict(Counter(f"Z={int(r['zemzev_pass'])},P={int(r['pdg_pass'])}" for r in audit))
    write_csv(out/'flights.csv',sorted(flights,key=lambda r:(r['seed'],r['algorithm'])))
    write_csv(out/'summary.csv',aggregate);write_csv(out/'paired_results.csv',audit)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shutil.copyfile(root/'samples.json',out/'samples.json')
    shutil.copyfile(analysis/'analysis_manifest.json',out/'analysis_manifest.json')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'zemzev':'#2563a6','pdg':'#c66a17'}
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    plots=[(keys[0],'Horizontal position error (m)',5),(keys[2],'Horizontal speed (m/s)',1),('sink_speed_m_s','Downward contact speed (m/s)',None),(keys[-1],'Maximum full guidance call (ms)',20)]
    for ax,(key,label,limit) in zip(axs.flat,plots):
        for law in colors:
            a=np.sort([r[key] for r in flights if r['algorithm']==law and r[key] is not None])
            ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=law.upper(),color=colors[law])
        if limit is not None: ax.axvline(limit,color='.35',ls='--',lw=1)
        else: ax.axvspan(1,2,color='.5',alpha=.15)
        ax.set(xlabel=label,ylabel='Empirical cumulative fraction',ylim=(0,1.02));ax.grid(alpha=.2)
    axs[0,0].legend();fig.suptitle('MC-1: SAOCOM-1A nominal, 100 paired sensor seeds')
    fig.savefig(out/'distributions.png',dpi=200);fig.savefig(out/'distributions.pdf')
    with PdfPages(out/'MC1_results.pdf') as pdf:
        overview=plt.figure(figsize=(10,7));ax=overview.add_subplot();ax.axis('off')
        lines=['MC-1: SAOCOM-1A nominal sensor-seed Monte Carlo','',
               '100 independent sensor seeds (1000-1099), two guidance methods; 200 flights.',
               'Vehicle/environment and guidance settings fixed to the existing nominal case.','']
        for law,s in summary['algorithms'].items():
            lo,hi=s['overall_wilson95'];lines.extend([f"{law.upper()}: terminal {s['terminal_passes']}/100; overall {s['overall_passes']}/100",f'Overall pass proportion, Wilson 95% CI: {lo:.1%} to {hi:.1%}',f"Physical outcomes: {s['outcomes']}",f"Failed checks: {s['failed_checks']}",''])
        lines.extend([f"Matched landing-input pairs: {len(audit)}; integrity errors: 0.",
                      'Pass proportions apply to this simulator and sensor uncertainty model.',
                      'Host timing affects plan acceptance; compute delay is not modeled in flight time.'])
        ax.text(.02,.97,'\n'.join(lines),va='top',fontsize=12,linespacing=1.5)
        pdf.savefig(overview);pdf.savefig(fig);plt.close(overview)
    plt.close(fig)
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='statistics'} for k,v in summary['algorithms'].items()},indent=2))


if __name__=='__main__':main()
