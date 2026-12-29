"""Run with Python 3.11 from the project root. Outputs beside this script."""
import ast,io,hashlib,json,os
from pathlib import Path
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import lru_cache
out=Path(__file__).resolve().parent
cache=out/'cache'
cache.mkdir(exist_ok=True)
R=Path('research_results')
E=Path('research_experiments')
D=Path('data/e8_ghcnh')
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def check(b,msg):
 if not b:raise ValueError(str(msg))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
# Run only the original data loader. No model imports, training or inference.
node=next(n for n in ast.parse(Path('climate_zone_train.py').read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='load_station')
exec(compile(ast.Module(body=[node],type_ignores=[]),'climate_zone_train.py','exec'))
roster=pd.read_csv(D/'stations.csv')
rh=digest(D/'stations.csv')
dirs={'expanded':D/'hourly','IEM':Path('data/climate_zone'),'GHCNh':R/'ghcnh_2020_2025/v1/hourly'}
core='OMDB SLLP KLAX KATL BIKF EGLL WSSS'.split()
def harmonic(cal):
 h=cal.hour.to_numpy()*2*np.pi/24
 a=(cal.dayofyear.to_numpy()-1)*2*np.pi/np.where(cal.is_leap_year,366,365)
 u=np.stack([np.sin(h),np.cos(h)],axis=1)
 v=np.stack([np.sin(a),np.cos(a)],axis=1)
 return np.column_stack([np.ones(len(cal)),u,v,(u[:,:,None]*v[:,None,:]).reshape(-1,4)])
def masks(raw,t):
 good=np.isfinite(raw)
 complete=good[t[:,None]+np.arange(-24,3)].all((1,2))
 idx=np.arange(len(raw))[:,None]
 last=np.maximum.accumulate(np.where(good,idx,-100),axis=0)
 j=t[:,None]+np.arange(-7,0)
 cross=((last[j]<t[:,None,None]-7)&(j[:,:,None]-last[j]<=6)).any((1,2))
 return complete,cross,last
def setup(key):
 a,s=key
 folder=dirs[a]
 files={p.name:digest(p) for p in folder.glob(s+'_*.csv')}
 cal,raw,scaled,filled,rows,mu,sd=load_station(folder,s,7,3,False)
 n=len(cal);tr=int(n*.7);va=int(n*.9)
 if a=='expanded':
  check(n==52608 and [str(cal[i]) for i in [0,tr-1,tr,va-1,va,n-1]]==['2020-01-01 00:00:00','2024-03-14 08:00:00','2024-03-14 09:00:00','2025-05-26 18:00:00','2025-05-26 19:00:00','2025-12-31 23:00:00'],s)
  check(len(files)==1 and next(iter(files.values()))==roster.set_index('station').loc[s,'sha256'],s)
 require=np.isfinite(raw).all(1)
 idx=np.arange(n)
 used=[]
 info=dict(archive=a,station=s,train_end=str(cal[tr-1]),val_start=str(cal[tr]),val_end=str(cal[va-1]),test_start=str(cal[va]),test_end=str(cal[-1]))
 exp={}
 for part,i,j in [('train',0,tr),('val',tr,va),('test',va,n)]:
  t=np.array(rows[part])
  expected=np.where((idx>=max(7,i))&(idx+2<j)&require&np.roll(require,-1)&np.roll(require,-2))[0]
  check(np.array_equal(t,expected),(key,part))
  targets=t[:,None]+np.arange(3)
  used.append(np.unique(targets))
  info[part+'_origins']=len(t)
  info[part+'_24h_origins']=int((t>=24).sum())
  if part!='train':exp[part]=(cal[t-1].to_numpy(),cal[targets.ravel()].to_numpy(),raw[targets.ravel(),0])
 check(all(not np.intersect1d(u,v).size for k,u in enumerate(used) for v in used[k+1:]),s)
 complete,cross,last=masks(raw,t)
 source=np.where(idx[:,None]-last<=6,last,-1)
 for k in [0,1]:
  check(np.allclose(filled[:,k],np.where(source[:,k]>=0,scaled[source[:,k],k],0)),s)
 if a=='expanded':
  now=t-1
  # Carry the last observed temperature across a missing origin, as in the original persistence baseline.
  prior=last[now,0];check((prior>=0).all(),s)
  design=harmonic(cal)
  train=(idx<tr)&np.isfinite(raw[:,0])
  beta,_,rank,_=np.linalg.lstsq(design[train],raw[train,0],rcond=None)
  check(rank==9,s)
  C=design@beta
  y=raw[targets,0].astype(float)
  ordinary=np.broadcast_to(raw[prior,0,None],y.shape)
  adjusted=ordinary+C[targets]-C[now,None]
  np.savez(cache/(s+'.npz'),y=y,complete=complete,cross=cross,ordinary=ordinary,adjusted=adjusted,age=now-prior,beta=beta,t=t)
  info.update(complete=int(complete.sum()),cross=int(cross.sum()),missing_current=int((prior!=now).sum()),max_age=int((now-prior).max()))
 return info,exp,files,mu,sd
@lru_cache(None)
def codehash(n):
 return digest(E/n if (E/n).is_file() else Path(n))
def process(job):
 name,confhash,vhash,checkpoint=job
 p=Path(name); s,model,seed,arm=p.parts[-4:]
 a='expanded' if 'e8_ghcnh' in name else ('GHCNh' if 'ghcnh_' in name else 'IEM')
 dst=cache/(a+'_'+s+'_'+model+'_'+seed+'_'+arm+'.json')
 check(not dst.exists(), 'Use a new checks directory for a fresh audit')
 info,exp,files,mu,sd=prepared[a,s]
 cfg=read(p/'config.json')
 check(digest(p/'config.json')==confhash and digest(p/'val.json')==vhash and digest(p/'best.pth')==checkpoint,p)
 check((cfg['station'],cfg['model'],'seed_'+str(cfg['seed']),'in%d_%s'%(cfg['history'],cfg['mode']))==(s,model,seed,arm),p)
 check(cfg['data']==(next(iter(files.values())) if a=='expanded' else files),('data',p))
 check(all(codehash(n)==h for n,h in cfg['code'].items()),('code',p))
 check(np.allclose(cfg['mean'],mu,atol=1e-4) and np.allclose(cfg['std'],sd,atol=1e-4),('stats',p,cfg['mean'],mu,cfg['std'],sd))
 result=dict(archive=a,station=s,model=model,seed=cfg['seed'],arm=arm,checkpoint=checkpoint,path=name)
 for part in ['val','test']:
  m=read(p/(part+'.json'))
  b=(p/(part+'.csv')).read_bytes()
  check(m['checkpoint_sha256']==checkpoint and sha(b)==m['forecast_sha256'],(p,part))
  if part=='val':epoch=m['best_epoch']
  check(epoch==m['best_epoch'],p)
  frame=pd.read_csv(io.BytesIO(b))
  o,t,y=exp[part]
  check(len(frame)==3*len(o)==3*m['metrics']['windows'],p)
  check(np.array_equal(frame.lead.to_numpy(),np.tile([1,2,3],len(o))) and np.array_equal(frame.origin_bin.to_numpy('datetime64[s]'),np.repeat(o,3)) and np.array_equal(frame.target_bin.to_numpy('datetime64[s]'),t),('times',p,part))
  check(np.allclose(frame.observed_c,y,rtol=0,atol=1e-5),(p,'observations',part))
  err=frame.predicted_c.to_numpy()-frame.observed_c.to_numpy()
  check(np.isfinite(err).all() and abs(abs(err).mean()-m['metrics']['temperature_mae'])<1e-5 and abs(np.sqrt(np.mean(err**2))-m['metrics']['temperature_rmse'])<1e-5,(p,part,'metrics'))
  result[part]=m['forecast_sha256']
  result[part+'_mae']=m['metrics']['temperature_mae']
  result[part+'_rh']=m['metrics']['humidity_mae']
  result['lr']=cfg.get('learning_rate','source default')
  result['settings']=str([cfg.get(k) for k in ['epochs','patience','batch_size','hidden','residual','out_steps']])
  result['features']=len(cfg['features'])
  for lead in [1,2,3]:
   result[part+str(lead)]=m['metrics']['per_horizon'][str(lead)]['temperature_mae']
  if part=='test':
   result.update(epoch=epoch,test_json=sha((p/'test.json').read_bytes()),config=confhash,val_json=vhash,mae=m['metrics']['temperature_mae'],rmse=m['metrics']['temperature_rmse'],test_count=m['metrics']['windows'],torch=cfg['torch'],numpy=cfg['numpy'],pandas=cfg['pandas'])
  if part=='test':np.save(dst.with_suffix('.npy'),frame.predicted_c.to_numpy().reshape(-1,3))
 dst.write_text(json.dumps(result))
 return result
if __name__=='__main__':
 jobs=[]
 for dirname,field in [('heldout_plan_b_v1','runs'),('core_test_v1','jobs')]:
  q=E/dirname
  lock=read(q/('frozen.json' if field=='runs' else 'manifest.json'))
  check(lock['protocol']==digest(q/'protocol.md') and lock['script']==digest(q/'evaluate.py'),q)
  if field=='runs':check(lock['roster']==rh,q)
  jobs+=lock[field]
 check(len(set(j[0] for j in jobs))==len(jobs)==2320,'manifest')
 keys=[('expanded',s) for s in roster.station]+[(a,s) for a in ['IEM','GHCNh'] for s in core]
 with ThreadPoolExecutor(6) as pool:
  prepared=dict(zip(keys,pool.map(setup,keys)))
  info=pd.DataFrame([v[0] for v in prepared.values()])
  info.to_csv(out/'partition_checks.csv',index=False)
  print(info.groupby('archive').sum(numeric_only=True).to_string(),flush=True)
  results=[];issues=[]
  futures={pool.submit(process,j):j[0] for j in jobs}
  for i,f in enumerate(as_completed(futures),1):
   try:results.append(f.result())
   except Exception as exc:
    issues.append([futures[f],repr(exc)])
    if len(issues)<4:print(issues[-1],flush=True)
   if i%200==0:print(i,len(issues),'issues',flush=True)
 pd.DataFrame(issues,columns=['path','error']).to_csv(out/'audit_errors.csv',index=False)
 pd.DataFrame(results).to_csv(out/'file_audit.csv',index=False)
 check(not issues,len(issues))

