"""Post hoc analyses. Run from the project root after audit.py."""
from pathlib import Path
import numpy as np,pandas as pd,itertools
from audit import out,cache,R,D,roster,check,core,harmonic,masks
def put(df,name):
 df.to_csv(out/(name+'.csv'),index=False)
def score(pred,y):
 err=pred-y
 assert np.isfinite(err).all() and err.shape[-1]==3
 return np.stack([np.concatenate([v.mean(-2),v.mean((-2,-1))[...,None]],axis=-1) for v in [abs(err),err**2]],axis=-2)
def scores(pred,y):
 z=score(pred,y)
 z[...,1,:]=np.sqrt(z[...,1,:])
 return z
def tests():
 q=np.ones((60,2));q[30:37]=np.nan
 complete,cross,last=masks(q,np.array([37,38,43,44]))
 assert cross.tolist()==[True,True,False,False] and not complete.any()
 q=np.ones((60,2));q[29,1]=np.nan
 assert masks(q,np.array([53,54]))[0].tolist()==[False,True]
 assert np.allclose(scores(np.array([[2,1,0],[0,2,3]]),np.zeros((2,3)))[:,3],[8/6,np.sqrt(18/6)])
 assert harmonic(pd.date_range('2020',periods=25,freq='h')).shape==(25,9)
tests()
names=['none7','none24','both7','both24']
arms=['in7_none','in24_none','in7_both','in24_both']
seeds=[42,123,2024]
methods=['ordinary','adjusted']+names
metrics=['MAE','RMSE']
leads=['T+1','T+2','T+3','overall']
def load(a,s,m,k,arm):return np.load(cache/f'{a}_{s}_{m}_seed_{k}_{arm}.npy')
def intervals(v):
 return list(np.percentile(v,[2.5,97.5]))
def run():
 files=pd.read_csv(out/'file_audit.csv')
 assert len(files)==files.path.nunique()==2320
 baseline=[];counts=[];coefs=[]
 A=[];B=[]
 for site in roster.itertuples():
  s=site.station
  with np.load(cache/(s+'.npz')) as q:
   y=q['y'];mask=q['complete'];n=len(y);b=mask.sum()
   assert b>0,(s,b)
   counts.append([s,site.group,n,b,100*b/n,q['cross'].sum(),100*q['cross'].mean(),(q['age']>0).sum(),q['age'].max()])
   coefs.append([s,*q['beta']])
   t=q['t'];pred=np.array([[load('expanded',s,'lstm',k,a) for a in arms] for k in seeds])
   A.append(scores(pred,y))
   B.append(scores(pred[:,:,mask,:],y[mask]))
   baseline.append(scores(np.stack([q['ordinary'],q['adjusted']]),y))
   raw=pd.read_csv(D/'hourly'/(s+'_2020-2025.csv'))[['temp_c','relh']]
   obs=raw.notna().all(axis=1)
   assert np.array_equal(mask,obs.rolling(27).sum().values[t+2]==27)
   assert np.allclose(y,raw.temp_c.values[t[:,None]+np.arange(3)],atol=1e-5)
   assert np.allclose(q['ordinary'][:,0],raw.temp_c.ffill().values[t-1])
   last=pd.Series(np.where(obs,np.arange(len(obs)),np.nan)).ffill(limit=6).values
   assert np.array_equal((last[t[:,None]-7+np.arange(7)]<(t-7)[:,None]).any(1),q['cross'])
 counts=pd.DataFrame(counts,columns='station climate n_A n_B retained_pct cross7 cross7_pct missing_current max_age'.split())
 put(counts,'origin_counts')
 put(pd.DataFrame(coefs,columns='station intercept hour_sin hour_cos year_sin year_cos hs_ys hs_yc hc_ys hc_yc'.split()),'harmonic_coefficients')
 A=np.array(A);B=np.array(B);baseline=np.array(baseline)
 orig=pd.read_csv(R/'heldout_plan_b_v1/per_seed.csv')
 for k,metric in enumerate(['lead1','lead2','lead3','MAE','RMSE']):
  ref=orig[orig.metric==metric].set_index(['station','seed']).loc[list(itertools.product(roster.station,seeds)),names].values
  assert np.max(abs(ref-A[:,:,:,int(k==4),min(k,3)].reshape(-1,4)))<1e-5
 rng=np.random.RandomState(2024);g=roster.group.values
 boot=np.hstack([rng.choice(np.where(g==c)[0],(20000,10)) for c in sorted(set(g))])
 weights=np.stack([(boot==i).sum(1) for i in range(100)],axis=1)/100.
 ci=[];summary=[];station=[];perseed=[];cmp=[];pairs=[];bs=[]
 for mi,metric in enumerate(metrics):
  for li,lead in enumerate(leads):
   values=[]
   for group,arr in zip(['A','B'],[A,B]):
    v=arr[:,:,:,mi,li]
    a,b,c,d=v.transpose(2,0,1)
    u=np.stack([a,b,c,d,a-b,c-d,a-b-c+d],axis=2)
    x=u.mean(1);values.append(x)
    rs=weights@x
    ratio=100*rs[:,6]/rs[:,4]
    labels=names+['P_none','P_combined','delta']
    for i,s in enumerate(roster.station):
     station.append([s,g[i],group,metric,lead,*x[i],int(x[i,6]>0)])
     for z,k in enumerate(seeds):perseed.append([s,k,group,metric,lead,*u[i,z]])
    m=x.mean(0)
    summary.append([group,metric,lead,100,counts['n_'+group].sum(),100*counts['n_'+group].sum()/counts.n_A.sum(),*m,100*m[6]/m[4],(x[:,6]>0).sum(),*intervals(rs[:,6]),*intervals(ratio)])
    for name,est,reps in zip(labels+['reduction_pct'],[*m,100*m[6]/m[4]],[*rs.T,ratio]):
     ci.append(['E2',group,metric,lead,name,est,*intervals(reps)])
   diff=values[1]-values[0]
   ci.append(['E2','B-A',metric,lead,'delta',diff[:,6].mean(),*intervals(weights@diff[:,6])])
   allx=np.column_stack([baseline[:,:,mi,li],values[0][:,:4]])
   reps=weights@allx
   for i,method in enumerate(methods):
    ci.append(['E3-E4','A',metric,lead,method,allx[:,i].mean(),*intervals(reps[:,i])])
    cmp.append([method,metric,lead,allx[:,i].mean(),*intervals(reps[:,i])])
    if i<2:
     for j,s in enumerate(roster.station):bs.append([s,g[j],method,metric,lead,allx[j,i]])
   for i,j in itertools.combinations(range(6),2):
    label=methods[i]+' minus '+methods[j]
    ci.append(['E3-E4','A',metric,lead,label,(allx[:,i]-allx[:,j]).mean(),*intervals(reps[:,i]-reps[:,j])])
    for h,s in enumerate(roster.station):pairs.append([s,metric,lead,label,allx[h,i]-allx[h,j]])
 summary=pd.DataFrame(summary,columns=['group','metric','lead','stations','origins','retained_pct',*labels,'reduction_pct','positive','delta_low','delta_high','reduction_low','reduction_high'])
 put(summary,'complete_observation_summary')
 put(pd.DataFrame(station,columns=['station','climate','group','metric','lead',*labels,'positive']).merge(counts,on=['station','climate']),'complete_observation_sensitivity')
 put(pd.DataFrame(perseed,columns=['station','seed','group','metric','lead',*labels]),'matched_per_seed')
 put(pd.DataFrame(ci,columns='analysis group metric lead quantity estimate low high'.split()),'bootstrap_confidence_intervals')
 put(pd.DataFrame(cmp,columns='model metric lead estimate low high'.split()),'baseline_comparison_summary')
 put(pd.DataFrame(pairs,columns='station metric lead contrast difference'.split()),'paired_baseline_differences')
 base=pd.DataFrame(bs,columns='station climate model metric lead estimate'.split()).merge(counts,on=['station','climate'])
 for m,n in zip(methods,['persistence_test_results','climatology_persistence_results']):put(base[base.model==m],n)
 print(summary[summary.lead=='overall'].to_string(index=False))
 print(pd.DataFrame(cmp).pivot(index=0,columns=[1,2],values=3).round(5))

def archive():
 q=R/'core_test_v1/paired'
 ref=pd.read_csv(q/'per_seed.csv')
 ref=ref[ref.lead==0].set_index(['archive','site','model','seed'])
 cover=pd.read_csv(q/'coverage.csv').set_index('site')
 records=[]
 for s in core:
  obs={}
  for a in ['IEM','GHCNh']:
   path=R/('v1' if a=='IEM' else 'ghcnh_2020_2025/v1')/'main'/s/'lstm/seed_42/in7_none/test.csv'
   z=pd.read_csv(path)
   obs[a]=(pd.DatetimeIndex(z.origin_bin[::3]),z.observed_c.to_numpy().reshape(-1,3))
  shared=obs['IEM'][0].intersection(obs['GHCNh'][0])
  assert len(shared)==cover.loc[s,'origins']
  for a,(idx,yy) in obs.items():
   take=idx.get_indexer(shared)
   for m in ['lstm','kansformer','tcn','tcn_extended']:
    values=[]
    for k in seeds+[2025,2026]:
     v=np.array([abs(load(a,s,m,k,arm)[take]-yy[take]).mean() for arm in arms])
     assert np.allclose(v,ref.loc[(a,s,m,k),names],atol=1e-10,rtol=0)
     values.append([*v,v[0]-v[1]-v[2]+v[3]])
    records.append([s,a,m,len(shared),*np.mean(values,0),np.std(values,axis=0,ddof=1)[-1]])
 z=pd.DataFrame(records,columns=['station','archive','model','shared_origins',*names,'delta','delta_seed_sd'])
 z['absolute_archive_delta_gap']=z.groupby(['station','model']).delta.transform(lambda v:v.max()-v.min())
 put(z,'seven_station_archive_comparison')
 print(z.groupby('model').absolute_archive_delta_gap.agg(['mean','max']))
if __name__=='__main__':
 run()
 archive()

