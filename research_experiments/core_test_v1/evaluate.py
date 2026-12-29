"""Seven-site held-out architecture comparison. Run from project root."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import sys, subprocess, json, hashlib, io, argparse
import numpy as np
import pandas as pd
R=Path('research_results')
roots={'IEM':R/'v1','GHCNh':R/'ghcnh_2020_2025/v1'}
out=R/'core_test_v1'
here=Path(__file__).resolve().parent
sites='OMDB SLLP KLAX KATL BIKF EGLL WSSS'.split()
models=['lstm','kansformer','tcn','tcn_extended']
seeds=[42,123,2024,2025,2026]
arms=[(7,'none'),(24,'none'),(7,'both'),(24,'both')]
jobs=list(product(roots,sites,models,seeds,arms))
def folder(j):
    a,s,m,k,(w,c)=j
    return roots[a]/('e3b' if m=='tcn_extended' else 'main')/s/m/f'seed_{k}'/f'in{w}_{c}'
def check(ok,msg):
    if not ok: raise ValueError(str(msg))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def verify(j):
    a,s,m,k,(w,c)=j
    p=folder(j)
    cfg=read(p/'config.json')
    check([cfg[f] for f in ['station','model','seed','history','mode','out_steps','residual']]==[s,m,k,w,c,3,False],p)
    val=read(p/'val.json')
    chk=sha(p/'best.pth')
    check(chk==val['checkpoint_sha256'],p)
    return [p.as_posix(),sha(p/'config.json'),sha(p/'val.json'),chk]
def freeze(mode):
    with ThreadPoolExecutor(8) as pool: records=list(pool.map(verify,jobs))
    cap=here/'manifest.json'
    spec=dict(jobs=records,script=sha(Path(__file__)),protocol=sha(here/'protocol.md'))
    if mode=='prepare' and not cap.exists():cap.write_text(json.dumps(spec,indent=1))
    check(read(cap)==spec,'Frozen manifest mismatch')
    print('Verified',len(records),'checkpoints',flush=True)
def export(j):
    a,s,m,k,(w,c)=j
    p=folder(j)
    meta=read(p/'test.json')
    val=read(p/'val.json')
    for key in ['checkpoint_sha256','best_epoch']:check(meta[key]==val[key],p)
    b=(p/'test.csv').read_bytes()
    check(hashlib.sha256(b).hexdigest()==meta['forecast_sha256'],p)
    t=pd.read_csv(io.BytesIO(b))
    origins=pd.to_datetime(t.origin_bin)
    target=pd.to_datetime(t.target_bin)
    cov=coverage[a].loc[s]
    n=int(cov.windows_7)
    check(n==meta['metrics']['windows'] and np.array_equal(t.lead.values,np.tile([1,2,3],n)),p)
    check((origins.values.reshape(-1,3)==origins.values[::3,None]).all() and origins.nunique()==n,p)
    check((target==origins+pd.to_timedelta(t.lead,unit='h')).all() and target.min()>=pd.Timestamp(cov.start) and target.max()<=pd.Timestamp(cov.end),p)
    err=np.abs(t.observed_c.values-t.predicted_c.values).reshape(-1,3)
    check(np.isclose(err.mean(),meta['metrics']['temperature_mae'],atol=1e-5),p)
    return pd.DatetimeIndex(origins.values[::3]),t.observed_c.values,err
def summarize(partial):
    global coverage
    coverage={}
    for a,r in roots.items():
        f=pd.read_csv(r/'station_coverage.csv')
        coverage[a]=f[f.partition=='test'].set_index('station')
    dest=out/('iem_existing' if partial else 'paired')
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]; counts=[]
    for s in sites:
        ar=['IEM'] if partial else list(roots)
        ms=models[:3] if partial else models
        refs={a:export((a,s,'lstm',42,arms[0])) for a in ar}
        common=refs['IEM'][0]
        if not partial:common=common.intersection(refs['GHCNh'][0])
        check(len(common)>0,s)
        counts.append([s,len(common),common.min(),common.max()])
        for a in ar:
            idx,obs,_=refs[a]
            take=idx.get_indexer(common)
            for m,k in product(ms,seeds):
                scores=[]
                for arm in arms:
                    j=(a,s,m,k,arm)
                    times,y,err=export(j)
                    check(times.equals(idx) and np.array_equal(obs,y),folder(j))
                    e=err[take]
                    scores.append([e.mean()]+list(e.mean(0)))
                for lead,(u,v,b,c) in enumerate(zip(*scores)):
                    rows.append([a,s,m,k,lead,u,v,b,c,u-v,b-c,u-v-b+c,v-b])
        print(s,len(common),'origins',flush=True)
    cols='archive site model seed lead none7 none24 both7 both24 penalty_none penalty_both interaction none24_minus_both7'.split()
    df=pd.DataFrame(rows,columns=cols)
    site=df.groupby(cols[:3]+['lead'])[cols[5:]].mean().reset_index()
    agg=site.groupby(['archive','model','lead'])[cols[5:]].mean().reset_index()
    for name,x in [('per_seed',df),('station',site),('summary',agg),('coverage',pd.DataFrame(counts,columns=['site','origins','first','last']))]:
        x.to_csv(dest/(name+'.csv'),index=False)
    print(agg[agg.lead==0].round(5).to_string(index=False),flush=True)
    if not partial:
        paired=site[site.lead==0].set_index(['archive','site','model'])['interaction'].unstack('model')
        paired['extended_minus_original']=paired.tcn_extended-paired.tcn
        paired.to_csv(dest/'architecture_contrasts.csv')
        print('Complete. Verified 1120 paired exports.')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','run','summary','status'])
    mode=ap.parse_args().mode
    if mode=='status':
        for a in roots:
            for m in models:
                print(a,m,sum((folder(j)/'test.json').exists() for j in jobs if j[0]==a and j[2]==m),'/ 140')
        return
    freeze(mode)
    if mode=='run':
        check(sys.platform=='linux','Linux only')
        for line in ['run_tcn_extended.py --source iem','ghcnh_experiments.py main','run_tcn_extended.py --source ghcnh']:
            subprocess.run([sys.executable,'-u','research_experiments/'+line.split()[0]]+line.split()[1:]+['--test'],check=True)
    summarize(mode=='prepare')
if __name__=='__main__':main()

