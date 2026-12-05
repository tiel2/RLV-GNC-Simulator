"""Run from simulator/ with PYTHONPATH=. to reproduce archived diagnostics."""
import json,csv
from pathlib import Path
import numpy as np
from f9sim.sim import Simulation,Config
from f9sim.guidance import landing_state
root=Path('build/mc1_100_20261204/runs/mc1');rows=[]
for seed in [1000,1039,1059,1002]:
 p=root/f'seed_{seed}/zemzev';job=json.loads((p/'job.json').read_text())['job'];sim=Simulation('saocom1a',Config(**job['resolved_config']),seed=seed)
 s=json.loads((p/'flight_summary.json').read_text());g=json.loads((p/'guidance_log.json').read_text());pre=[r for r in g if r['time_s']<s['contact_s']-1e-8];cut=next((r for r in pre if r['engine_cutoff_reason']),None)
 row=dict(seed=seed,sink=s['v_sink'])
 for label,r in [('last',pre[-1]),('cut',cut)]:
  if r is None:continue
  x=r['truth_state_eci'];pos,vel=landing_state(sim.earth,r['time_s'],x[:3],x[3:6],sim.fm.target_ecef,sim.fm.target_enu)
  htd=sim.mm.lookup(x[13],False,False,sim.body.gas_mass(x))[2]-sim.fm.x_pad
  row.update({label+'_before_contact':s['contact_s']-r['time_s'],label+'_true_clearance':pos[2]-htd,label+'_estimated_clearance':r['estimated_cg_position_enu_m'][2]-htd,label+'_true_sink':-vel[2],label+'_estimated_sink':-r['estimated_cg_velocity_enu_m_s'][2],label+'_thrust_delivered':r['delivered_thrust_n'],label+'_cutoff_reason':r['engine_cutoff_reason']})
 rows.append(row)
 print(row)
with open('../reports/project3/results/mc1/failure_analysis/representative_states.json','w') as f:json.dump(rows,f,indent=2)
