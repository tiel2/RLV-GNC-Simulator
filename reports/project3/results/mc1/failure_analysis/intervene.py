"""Diagnostic only: true-height input injection is not an onboard algorithm.
Run: simulator/.venv/bin/python <this file> SEED truth_height|predict [zemzev|pdg].
"""
import sys,json,os
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(REPO/'simulator'))
from f9sim.sim import Simulation,Config
from analysis.project3 import evaluate_terminal
seed=int(sys.argv[1]);mode=sys.argv[2];law=sys.argv[3] if len(sys.argv)>3 else 'zemzev'
root=REPO/'simulator/build/mc1_100_20261204/runs/mc1'/f'seed_{seed}'/law
job=json.loads((root/'job.json').read_text())['job']
class HeightDiagnostic(Simulation):
 def _nav_state(self,x):
  nav,m=super()._nav_state(x)
  if self.fm.diag.get('guidance_capture_time_s',float('inf'))<=2 or getattr(self,'height_active',False):
   if not getattr(self,'height_active',False):self.intervention_time=self.nav.t
   self.height_active=True
   up=self.earth.eci_to_ecef(self.nav.t).T@self.fm.up_t
   nav['r']=nav['r']+up*np.dot(np.asarray(x[:3])-nav['r'],up)
  return nav,m
cfg=Config(**job['resolved_config'])
if mode=='predict':cfg.vertical_contact_mode='predict'
sim=(HeightDiagnostic if mode=='truth_height' else Simulation)(job['mission'],cfg,seed=seed)
result=sim.run();s=result.summary();log=result.guidance_log
arch=json.loads((root/'guidance_log.json').read_text())[0]
np.testing.assert_allclose(log[0]['truth_state_eci'],arch['truth_state_eci'],rtol=0,atol=1e-8)
for k in ['estimated_cg_position_enu_m','estimated_cg_velocity_enu_m_s']:
 np.testing.assert_allclose(log[0][k],arch[k],rtol=0,atol=1e-8)
score=evaluate_terminal(s['pad_center_enu_m'],s['cg_velocity_deck_enu_m_s'],max(r['guidance_time_s'] for r in log),s)
out=Path(__file__).resolve().parent;out.mkdir(parents=True,exist_ok=True)
row=dict(seed=seed,mode=mode,algorithm=law,baseline_sink=json.loads((root/'flight_summary.json').read_text())['v_sink'],sink=s['v_sink'],miss=s['miss'],v_lat=s['v_lat'],outcome=s['outcome'],terminal_pass=score['terminal_pass'],overall_pass=score['pass'],checks=score['checks'],entry_matched=True,intervention_time=getattr(sim,'intervention_time',None),contact_time=result.contact_t,radar_bias=sim.radar.bias,radar_scale=sim.radar.sf)
(out/f'{seed}_{law}_{mode}.json').write_text(json.dumps(row,indent=2))
(out/f'{seed}_{law}_{mode}_trace.json').write_text(json.dumps([r for r in log if r['time_s']>=result.contact_t-3],default=lambda v: v.item() if isinstance(v,np.generic) else v.tolist()))
print(json.dumps(row),flush=True)
