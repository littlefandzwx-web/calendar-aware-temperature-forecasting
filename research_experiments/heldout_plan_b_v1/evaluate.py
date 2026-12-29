"""Run from project root. No training. See protocol.md."""
import argparse,csv,hashlib,json,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
here=Path(__file__).resolve().parent
base=Path('research_results/e8_ghcnh/v1')
data=Path('data/e8_ghcnh')
out=Path('research_results/heldout_plan_b_v1')
roster=data/'stations.csv'
with roster.open(encoding='utf-8-sig') as f:
    sites=list(csv.DictReader(f))
seeds=[42,123,2024]
arms=[(7,'none'),(24,'none'),(7,'both'),(24,'both')]
jobs=[(s,k,w,m) for s in sites for k in seeds for w,m in arms]
def require(ok,msg):
    if not ok:raise ValueError(str(msg))
require(len(set(s['station'] for s in sites))==len(sites)==100,'Roster')
def path(j):
    s,k,w,m=j
    return base/s['station']/'lstm'/('seed_%s'%k)/('in%s_%s'%(w,m))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,sort_keys=True))
    tmp.replace(p)
def audit(j):
    s,k,w,m=j
    p=path(j)
    cfg=read(p/'config.json')
    val=read(p/'val.json')
    require([cfg[a] for a in ['station','seed','history','mode','model','out_steps','data','roster_sha256','code']]==[s['station'],k,w,m,'lstm',3,s['sha256'],rh,code],p)
    require(sha(p/'best.pth')==val['checkpoint_sha256'],p)
    return [p.as_posix(),sha(p/'config.json'),sha(p/'val.json'),val['checkpoint_sha256']]
def preflight(mode):
    global rh,code
    rh=sha(roster)
    code={n:sha((Path('research_experiments') if n not in ['baseline_models.py','climate_zone_train.py'] else Path('.'))/n) for n in read(path(jobs[0])/'config.json')['code']}
    with ThreadPoolExecutor(8) as pool: runs=list(pool.map(audit,jobs))
    lock=here/'frozen.json'
    manifest=dict(roster=rh,code=code,protocol=sha(here/'protocol.md'),script=sha(Path(__file__)),runs=runs)
    if mode=='freeze' and not lock.exists():
        require(not any((path(j)/n).exists() for j in jobs for n in ['test.json','test.csv']),'Existing test output before freeze')
        save(lock,manifest)
    require(read(lock)==manifest,'Frozen protocol, script or inputs changed')
    print('Verified 1200 checkpoints and configurations. Lock',sha(lock),flush=True)
def summarize():
    import pandas as pd
    rows=[]
    for i,s in enumerate(sites):
        ref=None
        for j in jobs[12*i:12*i+12]:
            p=path(j)
            t=read(p/'test.json')
            v=read(p/'val.json')
            require(t['checkpoint_sha256']==v['checkpoint_sha256'] and t['best_epoch']==v['best_epoch'] and t['forecast_sha256']==sha(p/'test.csv'),p)
            z=pd.read_csv(p/'test.csv')
            a=t['metrics']
            require(len(z)==a['windows']*3>0 and np.array_equal(z.lead.values,np.tile([1,2,3],a['windows'])),p)
            times=pd.to_datetime(z.target_bin)
            origins=pd.to_datetime(z.origin_bin)
            require(times.min()>=pd.Timestamp('2025-05-26 19:00') and times.max()<=pd.Timestamp('2025-12-31 23:00'),p)
            require((times==origins+pd.to_timedelta(z.lead,unit='h')).all() and origins.nunique()==a['windows'] and not z.duplicated(['origin_bin','lead']).any(),p)
            pairs=z[['origin_bin','target_bin','observed_c']]
            if ref is None:ref=pairs
            require(ref.equals(pairs),p)
            errors=(z.observed_c-z.predicted_c).values.reshape(-1,3)
            scores=[a['temperature_mae'],a['temperature_rmse'],a['humidity_mae']]+[a['per_horizon'][str(h)]['temperature_mae'] for h in (1,2,3)]
            require(np.isfinite(scores).all() and np.allclose(scores[:2]+scores[3:],[np.abs(errors).mean(),np.sqrt((errors**2).mean())]+list(np.abs(errors).mean(0)),atol=1e-5),p)
            rows.append(scores)
    out.mkdir(exist_ok=True,parents=True)
    A=np.array(rows).reshape(100,3,4,6)
    fields=['none7','none24','both7','both24','gain7','gain24','penalty_none','penalty_both','interaction','none24_minus_both7']
    rng=np.random.RandomState(2024)
    groups=np.array([s['group'] for s in sites])
    boot=np.hstack([rng.choice(np.where(groups==g)[0],(20000,10)) for g in sorted(set(groups))])
    summary=[]; detail=[]
    for h,metric in enumerate(['MAE','RMSE','RH_MAE','lead1','lead2','lead3']):
        a,b,c,d=A[:,:,:,h].transpose(2,0,1)
        X=np.stack([a,b,c,d,a-c,b-d,a-b,c-d,a-b-c+d,b-c],axis=2)
        for k,seed in enumerate(seeds):
            df=pd.DataFrame(X[:,k],columns=fields)
            df['station']=[s['station'] for s in sites]
            df['group']=groups
            df['seed']=seed
            df['metric']=metric
            detail.append(df)
        x=X.mean(1)
        for n,name in enumerate(fields):
            y=x[:,n]
            summary.append([metric,name,y.mean()]+list(np.percentile(y[boot].mean(1),[2.5,97.5]))+[int((y>0).sum()),int((X[:,:,n]>0).all(1).sum())])
        if h==0:
            np.seterr(divide='ignore',invalid='ignore')
            ratio=100*x[boot,8].mean(1)/x[boot,6].mean(1)
            print('Penalty reduction (%)',100*x[:,8].mean()/x[:,6].mean(),np.percentile(ratio,[2.5,97.5]))
            pd.DataFrame(dict(reduction_pct=[100*x[:,8].mean()/x[:,6].mean()],low=[np.percentile(ratio,2.5)],high=[np.percentile(ratio,97.5)])).to_csv(out/'reduction.csv',index=False)
    pd.concat(detail).to_csv(out/'per_seed.csv',index=False)
    df=pd.DataFrame(summary,columns=['metric','contrast','mean','low','high','positive','positive_all_seeds'])
    df.to_csv(out/'summary.csv',index=False)
    print(df.iloc[:10].to_string(index=False))
    print('Complete: 1200 paired test exports verified.',out)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['freeze','check','run','summary','status'])
    mode=parser.parse_args().mode
    if mode=='status':
        print(sum((path(j)/'test.json').is_file() for j in jobs),'/ 1200 test result files')
        sys.exit()
    preflight(mode)
    if mode=='run':
        require(sys.platform=='linux','Linux server only')
        subprocess.run([sys.executable,'-u','research_experiments/run_e8.py','--plan','B','--test'],check=True)
    if mode in ('run','summary'):summarize()

