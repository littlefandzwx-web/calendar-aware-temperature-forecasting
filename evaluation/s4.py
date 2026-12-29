"""Generate both S4 panels from the audit cache and the archived origin masks."""
from analyze import *
rows=[]
for site in roster.station:
 with np.load(cache/(site+'.npz')) as z:
  for i,method in enumerate(methods):
   pred=z[method][None] if i<2 else np.stack([load('expanded',site,'lstm',k,arms[i-2]) for k in seeds])
   for sample,mask in [('all',z['age']>=0),('current_observed',z['age']==0)]:
    x=scores(pred[:,mask],z['y'][mask]).mean(0)
    for j,l in itertools.product(range(2),range(4)):rows.append([site,sample,method,metrics[j],leads[l],mask.sum(),x[j,l]])
s=pd.DataFrame(rows,columns='station subset model metric lead n score'.split())
g=roster.group.values;rng=np.random.RandomState(2024)
draws=np.hstack([rng.choice(np.flatnonzero(g==c),(20000,10)) for c in sorted(set(g))])
summary=[]
for (key,m,metric,lead),sub in s.groupby(['subset','model','metric','lead']):
 a=sub.set_index('station').loc[roster.station].score.values
 summary.append([key,m,metric,lead,len(a),sub.n.sum(),3 if m in names else 0,a.mean(),*intervals(a[draws].mean(1))])
y=pd.DataFrame(summary,columns='subset model metric lead stations origins seeds estimate low high'.split())
f='S4_persistence_benchmarks.csv'
cols=['subset','model','metric','lead']
pd.testing.assert_frame_equal(y.set_index(cols).sort_index(),pd.read_csv(out.parent/'summaries'/f).set_index(cols).sort_index(),atol=1e-12,rtol=0)
y.to_csv(out/f,index=False,mode='x')
print('PASS',len(y))
