from analyze import *
from audit import harmonic
def verify():
 z=pd.read_csv(out/'complete_observation_summary.csv')
 ci=pd.read_csv(out/'bootstrap_confidence_intervals.csv')
 # independent direct indexing for the primary bootstrap
 g=roster.group.values
 rng=np.random.RandomState(2024)
 ind=np.hstack([rng.choice(np.flatnonzero(g==k),(20000,10)) for k in sorted(set(g))])
 sta=pd.read_csv(out/'complete_observation_sensitivity.csv')
 for row in z.itertuples():
  h=sta[(sta.group==row.group)&(sta.metric==row.metric)&(sta.lead==row.lead)].set_index('station').loc[roster.station]
  u=h.delta.values[ind].mean(1);v=h.P_none.values[ind].mean(1)
  assert np.allclose([row.delta_low,row.delta_high],intervals(u)) and np.allclose([row.reduction_low,row.reduction_high],intervals(100*u/v))
  assert np.isclose(row.delta,h.delta.mean()) and (h.delta>0).sum()==row.positive
 # independent solution with normal equations, current-observation sensitivity
 rows=[];nold=0
 for s in roster.station:
  q=np.load(cache/(s+'.npz'))
  temp=pd.read_csv(D/'hourly'/(s+'_2020-2025.csv'),usecols=['temp_c']).temp_c.to_numpy()
  cal=pd.date_range('2020-01-01',periods=len(temp),freq='h')
  X=harmonic(cal);ok=np.isfinite(temp[:36825]);xx=X[:36825][ok]
  beta=np.linalg.solve(xx.T@xx,xx.T@temp[:36825][ok])
  assert np.allclose(beta,q['beta'],atol=1e-5)
  c=X@beta;t=q['t'];now=t-1;age=q['age'];nold+=int((age>6).sum())
  assert np.array_equal(age==0,np.isfinite(temp[now]))
  adjusted=temp[now-age,None]+c[t[:,None]+np.arange(3)]-c[now,None]
  assert np.allclose(adjusted,q['adjusted'],atol=1e-5)
  for model in methods:
   predictions=[q[model]] if model not in names else [load('expanded',s,'lstm',seed,arms[names.index(model)]) for seed in seeds]
   for grp,mask in [('current_observed',age==0),('all',age>=0)]:
    errors=np.stack(predictions)[:,mask]-q['y'][mask]
    rows.append([s,model,grp,int(mask.sum()),abs(errors).mean(),np.sqrt((errors**2).mean((1,2))).mean()])
 x=pd.DataFrame(rows,columns=['station','model','subset','origins','MAE','RMSE'])
 put(x,'current_observation_check')
 a=x.groupby(['model','subset'])[['MAE','RMSE']].mean()
 print(a.round(6).to_string(),nold,'ages >6')
 b=pd.read_csv(out/'baseline_comparison_summary.csv')
 assert np.allclose(b[b.lead=='overall'].pivot(index='model',columns='metric',values='estimate'),a.xs('all',level=1))
 print('Recalculation passed')
verify()

