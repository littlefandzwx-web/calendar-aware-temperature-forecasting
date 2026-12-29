"""Replay expanded-panel test outputs only. No training path or writes in run folders."""
import argparse,sys,json,hashlib,ast
from pathlib import Path
import torch,numpy as np,pandas as pd
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from baseline_models import LSTM
def functions(path,names):
 nodes=ast.parse((here/path).read_text(encoding='utf-8-sig')).body
 exec(compile(ast.Module(body=[x for x in nodes if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[]),path,'exec'),globals())
functions('climate_zone_train.py',['load_station','windows','scores'])
functions('research_experiments/pilot_climate.py',['features'])
functions('research_experiments/main_climate.py',['predict'])
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('output',type=Path);p.add_argument('--all',action='store_true')
 p.add_argument('--export',action='store_true',help='Save new row-level CSVs in output')
 a=p.parse_args();a.output.mkdir(parents=True);torch.set_num_threads(2)
 D=Path('data/e8_ghcnh');lock=json.loads(Path('research_experiments/heldout_plan_b_v1/frozen.json').read_text(encoding='utf-8-sig'))
 assert sha(D/'stations.csv')==lock['roster']
 jobs=sorted(lock['runs']);assert len(jobs)==1200
 site0=pd.read_csv(D/'stations.csv').station.iloc[0]
 last=None;rows=[]
 for name,confhash,vhash,checkpoint in jobs:
  run=Path(name);site=run.parts[-4]
  if not a.all and site!=site0:continue
  assert sha(run/'config.json')==confhash and sha(run/'val.json')==vhash and sha(run/'best.pth')==checkpoint
  cfg=json.loads((run/'config.json').read_text());m=json.loads((run/'test.json').read_text())
  assert m['checkpoint_sha256']==checkpoint and sha(run/'test.csv')==m['forecast_sha256']
  if site!=last:
   assert sha(D/'hourly'/f'{site}_2020-2025.csv')==cfg['data']
   cal,raw,scaled,base,idx,mu,sd=load_station(D/'hourly',site,7,3,False);last=site
  assert cfg['station']==site and cfg['model']=='lstm' and not cfg['residual']
  assert np.allclose(cfg['mean'],mu,atol=1e-4) and np.allclose(cfg['std'],sd,atol=1e-4)
  w=cfg['history'];inputs,names=features(cal,base,cfg['mode']);assert names==cfg['features']
  model=LSTM(len(names),64,3)
  model.load_state_dict(torch.load(run/'best.pth',map_location='cpu',weights_only=True),strict=True)
  starts=np.array(idx['test']);x,y=windows(inputs,scaled,starts,w,3)
  pred=predict(model,x);metrics=scores(pred,y,sd)
  assert pred.shape==(len(starts),3,2) and np.isfinite(pred).all()
  old=pd.read_csv(run/'test.csv');lead=np.tile([1,2,3],len(starts));origin=np.repeat(starts-1,3)
  assert np.array_equal(old.lead,lead) and pd.DatetimeIndex(old.origin_bin).equals(cal[origin]) and pd.DatetimeIndex(old.target_bin).equals(cal[origin+lead])
  err=np.abs(pred[:,:,0].ravel()*sd[0]+mu[0]-old.predicted_c.values)
  rh=pred[:,:,1].ravel()*sd[1]+mu[1];obs=raw[origin+lead,1]
  ds=[abs(metrics[k]-m['metrics'][k]) for k in ['humidity_mae','humidity_rmse']]
  dl=max(abs(metrics['per_horizon'][str(h)][k]-m['metrics']['per_horizon'][str(h)][k]) for h in [1,2,3] for k in ['humidity_mae','humidity_rmse'])
  rows.append([site,cfg['seed'],w,cfg['mode'],len(starts),err.max(),err.mean(),metrics['humidity_mae'],m['metrics']['humidity_mae'],*ds,dl,torch.__version__])
  if a.export:
   z=old[['origin_bin','target_bin','lead']].copy();z['observed_rh']=obs;z['regenerated_rh']=rh
   z.to_csv(a.output/(site+'_'+run.parent.name+'_'+run.name+'.csv.gz'),index=False)
  if len(rows)%12==0:print(site,len(rows),flush=True)
 assert len(rows)==(1200 if a.all else 12)
 z=pd.DataFrame(rows,columns='station seed history encoding origins max_temp_diff mean_temp_diff rh_mae saved_rh_mae rh_mae_diff rh_rmse_diff max_lead_rh_metric_diff torch'.split())
 z.to_csv(a.output/'metrics.csv',index=False);print(z.max(numeric_only=True))
if __name__=='__main__':main()
