"""Analyze archived MC-2/MC-1 paired flights and regenerate report figures.

No flights or optimization solves are rerun. Original host timings are retained.
"""
import csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
REPO=P.parents[3]
rows=list(csv.DictReader((P/'flights.csv').open()))
base=list(csv.DictReader((P.parent/'mc1/flights.csv').open()))
deltas=list(csv.DictReader((P/'mc1_comparison.csv').open()))
summary=json.loads((P/'summary.json').read_text())
analysis={'experiment':'MC-2 paired comparison with MC-1','campaign_id':summary['campaign_id'],'algorithms':{},'planner':{}}
for law in ['zemzev','pdg']:
 d=[r for r in deltas if r['algorithm']==law]
 a=summary['algorithms'][law]
 analysis['algorithms'][law]={'central_factor_delta_sink_pearson_r':float(pearsonr([float(r['central_engine_factor']) for r in d],[float(r['delta_sink_speed_m_s']) for r in d]).statistic),
  'overall_transitions':a['mc1_to_mc2_transitions'],'terminal_transitions':a['mc1_to_mc2_terminal_transitions'],
  'delta_statistics':a['paired_delta_statistics']}
 timeout_rows=[]
 heights=[]
 for seed in range(1000,1100):
  paths=[REPO/'simulator/build'/folder/f'seed_{seed}'/law for folder in ['mc1_100_20261204/runs/mc1','mc2_100_prepared_20261204/runs/mc2']]
  ss=[json.loads((p/'flight_summary.json').read_text()) for p in paths]
  eh=[s['milestones']['contact']['estimated_cg_position_enu_m'][2]-s['milestones']['contact']['cg_position_enu_m'][2] for s in ss]
  heights.append(eh[1]-eh[0])
 analysis['algorithms'][law]['paired_contact_height_change_rms_m']=float(np.sqrt(np.mean(np.array(heights)**2)))
for tag,folder in [('mc1','mc1_100_20261204/runs/mc1'),('mc2','mc2_100_prepared_20261204/runs/mc2')]:
 counts=Counter();sources=Counter();trials=[]
 for seed in range(1000,1100):
  path=REPO/'simulator/build'/folder/f'seed_{seed}/pdg'
  events=json.loads((path/'pdg_events.json').read_text())
  rejected=[r for r in events if r['status']!='valid']
  log=json.loads((path/'guidance_log.json').read_text()) if rejected else []
  for e in events:
   opt=e.get('diagnostics',{}).get('optimality')
   counts[e['status']]+=1
   if e['status']=='valid':counts['accepted_'+str(opt)]+=1
  for e in rejected:
   r=min(log,key=lambda r:abs(r['time_s']-e['time_s']));assert abs(r['time_s']-e['time_s'])<1e-6
   sources[r['source']]+=1
   trials.append(dict(seed=seed,time_s=e['time_s'],status=e['status'],reason=e.get('reason'),
     source=r['source'],capture_weight=r['capture_weight'],iterations=e.get('diagnostics',{}).get('iterations'),
     postcheck_passed=e.get('diagnostics',{}).get('postcheck',{}).get('passed')))
 analysis['planner'][tag]=dict(counts=counts,rejected_command_sources=sources)
 if tag=='mc2':timeout_rows=trials
(P/'analysis_findings.json').write_text(json.dumps(analysis,indent=2)+'\n')
with (P/'planner_rejections.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(timeout_rows[0]));w.writeheader();w.writerows(timeout_rows)
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors={'zemzev':'#1f5c99','pdg':'#b65f19'};labels={'zemzev':'ZEM/ZEV','pdg':'PDG'}
def save(fig,name):
 fig.savefig(P/(name+'.pdf'),bbox_inches='tight');fig.savefig(P/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.16,3),layout='constrained')
for ax,key,label in [(axs[0],'sink_speed_m_s','(a) Downward contact speed (m/s)'),(axs[1],'timing_guidance_max_ms','(b) Maximum full guidance call (ms)')]:
 for law in colors:
  for tag,data,style in [('MC-1',base,':'),('MC-2',rows,'-')]:
   v=np.sort([float(r[key]) for r in data if r['algorithm']==law]);assert len(v)==100
   ax.step(v,np.arange(1,101)/100,where='post',color=colors[law],ls=style,label=labels[law]+' '+tag,lw=1.1)
 ax.set(xlabel=label,ylabel='Cumulative fraction',ylim=(0,1.02));ax.grid(alpha=.2)
axs[0].axvspan(1,2,color='.7',alpha=.35);axs[0].legend(loc='lower right',fontsize=7)
axs[1].axvline(20,color='.3',ls='--',lw=1)
save(fig,'mc2_distributions_report')
fig,axs=plt.subplots(1,2,figsize=(7.16,3),layout='constrained')
for ax,law in zip(axs,['zemzev','pdg']):
 d=[r for r in deltas if r['algorithm']==law]
 ax.scatter([100*(float(r['central_engine_factor'])-1) for r in d],[float(r['delta_sink_speed_m_s']) for r in d],s=12,color=colors[law])
 ax.axhline(0,color='.4',ls=':',lw=1)
 ax.set(title=labels[law]+': r = %.3f'%analysis['algorithms'][law]['central_factor_delta_sink_pearson_r'],xlabel='Central-engine thrust deviation (%)',ylabel='Contact-speed change (m/s)');ax.grid(alpha=.2)
save(fig,'mc2_paired_effect_report')
print(json.dumps(analysis['planner'],indent=2))
