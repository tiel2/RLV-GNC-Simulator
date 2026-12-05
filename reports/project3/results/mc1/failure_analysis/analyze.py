"""Recompute MC-1 contact-height/cutoff diagnostics from archived logs."""
import json,csv
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import pearsonr
out=Path(__file__).resolve().parent
root=out.parents[4]/'simulator/build/mc1_100_20261204/runs/mc1'
out.mkdir(parents=True,exist_ok=True)
rows=[]
for folder in sorted(root.glob('*/*')):
 s=json.loads((folder/'flight_summary.json').read_text());g=json.loads((folder/'guidance_log.json').read_text());t=s['contact_s']
 c=s['milestones']['contact'];b=s['milestones']['capture_complete']
 pre=[r for r in g if r['time_s']<t-1e-8];last=pre[-1];cut=next((r for r in pre if r['engine_cutoff_reason']),None)
 hz=c['estimated_cg_position_enu_m'][2]-c['cg_position_enu_m'][2]
 vz=c['estimated_cg_velocity_enu_m_s'][2]-c['cg_velocity_enu_m_s'][2]
 row=dict(seed=int(folder.parent.name[5:]),algorithm=folder.name,sink=s['v_sink'],group='slow' if s['v_sink']<1 else 'fast' if s['v_sink']>2 else 'pass',
          contact_height_error=hz,contact_velocity_error=vz,capture_height_error=b['estimated_cg_position_enu_m'][2]-b['cg_position_enu_m'][2],
          last_capture_weight=last['capture_weight'],last_command=last['commanded_thrust_n'],last_delivered=last['delivered_thrust_n'],
          cutoff_reason=None if cut is None else cut['engine_cutoff_reason'],cutoff_to_contact=None if cut is None else t-cut['time_s'],
          terminal_capture_duration=t-b['time_s'],pdg_attempts=s.get('pdg_attempts'),pdg_accepted=s.get('pdg_accepted_plans'),
          last_sink_est=-last['estimated_cg_velocity_enu_m_s'][2],deadline_to_contact=t-s['guidance_deadline_s'])
 rows.append(row)
with (out/'diagnostics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for law in ['zemzev','pdg']:
 a=[r for r in rows if r['algorithm']==law];print('\n',law)
 print('corr height,sink',pearsonr([r['contact_height_error'] for r in a],[r['sink'] for r in a]))
 print('corr captureheight,sink',pearsonr([r['capture_height_error'] for r in a],[r['sink'] for r in a]))
 for group in ['slow','pass','fast']:
  b=[r for r in a if r['group']==group];print(group,'n',len(b),'altitude error min/median/max',np.quantile([r['contact_height_error'] for r in b],[0,.5,1]),'cutoff',Counter(r['cutoff_reason'] for r in b),'duration',np.quantile([r['terminal_capture_duration'] for r in b],[0,.5,1]))
 print('examples',[(r['seed'],round(r['sink'],3),round(r['contact_height_error'],3),r['cutoff_reason'],r['cutoff_to_contact']) for r in sorted(a,key=lambda r:r['sink'])[::20]])
print('all pdg planning',sum(r['pdg_attempts'] or 0 for r in rows),sum(r['pdg_accepted'] or 0 for r in rows))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
radar=list(csv.DictReader((out/'radar_bias.csv').open()))
summary={'flights':len(rows),'source':'MC-1 seeds 1000-1099; all baseline records preserved',
         'all_final_capture_weights_zero':all(r['last_capture_weight']==0 for r in rows),
         'pdg_attempts':sum(r['pdg_attempts'] or 0 for r in rows),
         'pdg_accepted':sum(r['pdg_accepted'] or 0 for r in rows),
         'radar_residual_height_correlation':float(pearsonr([float(r['residual_radar_bias']) for r in radar],[float(r['height_error']) for r in radar]).statistic),
         'radar_residual_height_rmse_m':float(np.sqrt(np.mean([(float(r['residual_radar_bias'])-float(r['height_error']))**2 for r in radar]))),
         'algorithms':{},'interventions':[]}
for law in ['zemzev','pdg']:
 a=[r for r in rows if r['algorithm']==law]
 summary['algorithms'][law]={'contact_height_error_range_m':[min(r['contact_height_error'] for r in a),max(r['contact_height_error'] for r in a)],
  'contact_velocity_error_abs_median_max_m_s':[float(np.median([abs(r['contact_velocity_error']) for r in a])),max(abs(r['contact_velocity_error']) for r in a)],
  'groups':{group:{'n':sum(r['group']==group for r in a),'cutoffs':dict(Counter(str(r['cutoff_reason']) for r in a if r['group']==group))} for group in ['slow','pass','fast']}}
for p in sorted(out.glob('*_truth_height.json'))+sorted(out.glob('*_predict.json')):
 summary['interventions'].append(json.loads(p.read_text()))
(out/'findings.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axs=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
x=[float(r['residual_radar_bias']) for r in radar];y=[float(r['height_error']) for r in radar]
axs[0].scatter(x,y,s=16);axs[0].plot([-.65,.8],[-.65,.8],'k--',lw=1)
axs[0].set(xlabel='Radar bias minus estimated bias (m)',ylabel='Estimated minus true CG height (m)',title='100 ZEM/ZEV flights: r = %.4f'%summary['radar_residual_height_correlation'])
for group,color in [('slow','#8c67af'),('pass','#238b45'),('fast','#d56a1c')]:
 a=[r for r in rows if r['algorithm']=='zemzev' and r['group']==group]
 axs[1].scatter([r['contact_height_error'] for r in a],[r['sink'] for r in a],s=20,label=group,color=color)
axs[1].axhspan(1,2,color='.5',alpha=.15);axs[1].set(xlabel='Estimated minus true CG height (m)',ylabel='Downward contact speed (m/s)',title='Height bias and contact speed');axs[1].legend(fontsize=8)
seeds=[1000,1039,1059];xx=np.arange(3)
for j,(mode,label,color) in enumerate([('baseline','Original','#555555'),('truth_height','True height (diagnostic)','#238b45'),('predict','Contact predictor','#c66a17')]):
 vals=[]
 for seed in seeds:
  if mode=='baseline':vals.append(next(r['sink'] for r in rows if r['seed']==seed and r['algorithm']=='zemzev'))
  else:vals.append(json.loads((out/f'{seed}_zemzev_{mode}.json').read_text())['sink'])
 axs[2].bar(xx+(j-1)*.24,vals,width=.24,label=label,color=color)
axs[2].axhspan(1,2,color='.5',alpha=.15);axs[2].set(xticks=xx,xticklabels=[str(s) for s in seeds],xlabel='Sensor seed',ylabel='Downward contact speed (m/s)',title='Matched diagnostic replays');axs[2].legend(fontsize=7)
for ax in axs:ax.grid(axis='y',alpha=.2)
fig.savefig(out/'failure_mechanism.png',dpi=200);fig.savefig(out/'failure_mechanism.pdf')
with PdfPages(out/'MC1_failure_analysis.pdf') as pdf:
 overview=plt.figure(figsize=(11.7,8.3));ax=overview.add_subplot();ax.axis('off')
 text=['MC-1 failure analysis','',
 'Observed: 200/200 flights settled; only vertical contact speed failed.',
 'ZEM/ZEV: 25 passes, 20 below 1 m/s, 55 above 2 m/s.',
 'PDG: 26 passes, 20 below 1 m/s, 54 above 2 m/s.','',
 'Dominant mechanism: residual radar bias -> altitude error -> terminal braking/cutoff.',
 f"Radar-bias residual vs height error: r={summary['radar_residual_height_correlation']:.4f} (100 seeds).",
 f"Residual-to-height agreement RMSE: {summary['radar_residual_height_rmse_m']:.4f} m.",
 'Positive height error: surface arrives before the controller expects; braking is incomplete.',
 'Negative height error: braking occurs early; either very slow contact or cutoff above ground.',
 'Shutdown tail-off (0.15 s) and subsequent descent further change contact speed.','',
 'Matched intervention: replace only the vertical position supplied to control after capture.',
 'ZEM/ZEV seed 1000: 3.395 -> 1.531 m/s; seed 1039: 0.015 -> 1.511 m/s;',
 'seed 1059: 2.959 -> 1.488 m/s. PDG seed 1000: 3.441 -> 1.510 m/s.',
 'All four diagnostic flights pass; entry states match their archived baselines.',
 'The uncorrected-state contact predictor still fails all three tested ZEM/ZEV seeds.','',
 'PDG accepts all 13,603 replans. Both laws reach the shared terminal controller.',
 'No evidence here attributes the MC-1 failures to planner infeasibility or call-time overruns.','',
 'True-height injection is an offline diagnostic, not a deployable fix.',
 'Three seeds identify representative mechanisms, not a validated 100-seed redesign.',
 'Further work: radar calibration / bias observability and uncertainty-aware terminal control.']
 ax.text(.01,.98,'\n'.join(text),va='top',fontsize=11,linespacing=1.45)
 pdf.savefig(overview);pdf.savefig(fig);plt.close(overview)
plt.close(fig)
print(json.dumps(summary,indent=2))
