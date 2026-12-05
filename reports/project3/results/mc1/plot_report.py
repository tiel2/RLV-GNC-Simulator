"""Regenerate report figures from published MC-1 CSV/JSON; no flights rerun."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'flights.csv').open()))
failure=list(csv.DictReader((P/'failure_analysis/diagnostics.csv').open()))
radar=list(csv.DictReader((P/'failure_analysis/radar_bias.csv').open()))
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors={'zemzev':'#1f5c99','pdg':'#b65f19'}
labels={'zemzev':'ZEM/ZEV','pdg':'PDG'}
def save(fig,name):
 fig.savefig(P/(name+'.pdf'),bbox_inches='tight');fig.savefig(P/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(7.16,4.9),layout='constrained')
items=[('terminal_horizontal_position_error_m','(a) Horizontal position error (m)',5),('terminal_horizontal_velocity_error_m_s','(b) Horizontal speed (m/s)',1),('sink_speed_m_s','(c) Downward contact speed (m/s)',None),('timing_guidance_max_ms','(d) Maximum full guidance call (ms)',20)]
for ax,(key,label,limit) in zip(axs.flat,items):
 for law in colors:
  a=np.sort([float(r[key]) for r in rows if r['algorithm']==law]);assert len(a)==100
  ax.step(a,np.arange(1,101)/100,where='post',label=labels[law],color=colors[law],ls='-' if law=='zemzev' else '--',lw=1.3)
 if limit is None:ax.axvspan(1,2,color='.7',alpha=.35);ax.axvline(1.5,color='.4',ls=':',lw=.8)
 else:ax.axvline(limit,color='.3',ls=':',lw=1)
 ax.set(xlabel=label,ylabel='Cumulative fraction',ylim=(0,1.02));ax.grid(alpha=.2)
axs[0,0].legend(loc='lower right');save(fig,'mc1_distributions_report')
fig,axs=plt.subplots(1,2,figsize=(7.16,3),layout='constrained')
x=np.array([float(r['residual_radar_bias']) for r in radar]);y=np.array([float(r['height_error']) for r in radar])
axs[0].scatter(x,y,s=10,color=colors['zemzev']);axs[0].plot([-.65,.85],[-.65,.85],ls=':',color='.3',lw=1)
axs[0].set(xlabel='Radar bias residual (m)',ylabel='Estimated minus true height (m)',title='(a) Altitude error: r = %.4f'%np.corrcoef(x,y)[0,1])
for group,color,marker in [('slow','#835795','v'),('pass','#287c45','o'),('fast','#b65f19','^')]:
 a=[r for r in failure if r['algorithm']=='zemzev' and r['group']==group]
 axs[1].scatter([float(r['contact_height_error']) for r in a],[float(r['sink']) for r in a],label=group,s=13,color=color,marker=marker)
axs[1].axhspan(1,2,color='.7',alpha=.35);axs[1].set(xlabel='Estimated minus true height (m)',ylabel='Downward contact speed (m/s)',title='(b) Terminal-speed response');axs[1].legend(loc='upper left')
for ax in axs:ax.grid(alpha=.2)
save(fig,'mc1_altitude_report')
fig,ax=plt.subplots(figsize=(7.16,2.5),layout='constrained')
cases=[(1000,'zemzev'),(1039,'zemzev'),(1059,'zemzev'),(1000,'pdg')]
for i,(seed,law) in enumerate(cases):
 r=json.loads((P/f'failure_analysis/{seed}_{law}_truth_height.json').read_text())
 ax.plot([i,i],[r['baseline_sink'],r['sink']],color='.5',lw=1)
 ax.scatter(i,r['baseline_sink'],color='.2',marker='x',s=35,label='Original' if i==0 else None,zorder=3)
 ax.scatter(i,r['sink'],color='#287c45',marker='o',s=25,label='True-height diagnostic' if i==0 else None,zorder=3)
ax.axhspan(1,2,color='.7',alpha=.35);ax.axhline(1.5,color='.4',ls=':',lw=.8)
ax.set(xticks=range(4),xticklabels=[f'{labels[law]}\nseed {seed}' for seed,law in cases],ylabel='Downward contact speed (m/s)',ylim=(0,3.8));ax.legend(ncols=2,loc='upper center');ax.grid(axis='y',alpha=.2)
save(fig,'mc1_diagnostic_report')
print('Generated three report figures from archived data.')
