"""Run from simulator/ with PYTHONPATH=. to reproduce archived diagnostics."""
import sys,json,pickle,csv
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr
from f9sim.params import P
root=Path('build/mc1_100_20261204/runs/mc1');rows=[]
for seed in range(1000,1100):
 rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[4]);bias=rng.normal(0,P('navigation.radar_alt_bias'));sf=rng.normal(0,P('navigation.radar_alt_scale'))
 p=root/f'seed_{seed}/zemzev';d=pickle.load(open(p/'flight.pkl','rb'));s=json.loads((p/'flight_summary.json').read_text());a=d['series'];idx=np.flatnonzero(a['t']<s['contact_s'])[-1]
 c=s['milestones']['contact'];rows.append(dict(seed=seed,radar_bias=bias,radar_scale=sf,estimated_radar_bias=a['nav_rb'][idx],residual_radar_bias=bias-a['nav_rb'][idx],height_error=c['estimated_cg_position_enu_m'][2]-c['cg_position_enu_m'][2],sink=s['v_sink']))
print('radar true bias vs height',pearsonr([r['radar_bias'] for r in rows],[r['height_error'] for r in rows]))
print('radar bias residual vs height',pearsonr([r['residual_radar_bias'] for r in rows],[r['height_error'] for r in rows]))
print('residual range',np.quantile([r['residual_radar_bias'] for r in rows],[0,.5,1]))
with open('../reports/project3/results/mc1/failure_analysis/radar_bias.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
