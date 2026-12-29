"""Exploratory sensitivity of held-out E8 contrasts to training-only indicators."""
import pandas as pd,numpy as np
from scipy.stats import rankdata
from pathlib import Path
r=Path('research_results')
out=r/'e9_test_v1'
out.mkdir(exist_ok=True)
s=pd.read_csv(r/'plan_b_analysis/stations.csv')
a=pd.read_csv(r/'heldout_plan_b_v1/per_seed.csv')
a=a[a.metric=='MAE'].copy()
seeds=[42,123,2024]
cols='none7 none24 both7 both24 gain7 gain24 penalty_none penalty_both interaction none24_minus_both7'.split()
assert len(a)==300 and not a.duplicated(['station','seed']).any() and set(a.seed)==set(seeds)
assert np.allclose(a.interaction,a.none7-a.none24-a.both7+a.both24)
weather='station group daily_amp annual_amp regularity temp_sd acf24 dtr dtr_complete'.split()
d=s[weather].merge(a.groupby(['station','group'])[cols].mean().reset_index(),on=['station','group'],validate='one_to_one').sort_values(['group','station']).reset_index(drop=True)
assert len(d)==100 and (d.groupby('group').size()==10).all()
Y=a.pivot(index='station',columns='seed',values='interaction').loc[d.station,seeds].to_numpy().T
assert np.allclose(Y.mean(0),d.interaction)
Y=np.vstack([Y,d.interaction.to_numpy()])
x=d[cols].to_numpy()

metrics=['dtr','acf24','daily_amp','annual_amp','temp_sd','regularity']
d['relative']=d.interaction/d.none7
def unit(x):
    x=x-x.mean(axis=-1,keepdims=True)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def rank(x):
    return unit(rankdata(x,axis=-1))
def within(x):
    z=rank(x).reshape(-1,10,10)
    return unit((z-z.mean(axis=2,keepdims=True)).reshape(-1,100))
rng=np.random.default_rng(42)
y=d.interaction.to_numpy()
boot=(rng.integers(10,size=(10000,10,10))+10*np.arange(10)[None,:,None]).reshape(-1,100)
by=rank(y[boot])
perm=(rng.random((20000,10,10)).argsort(axis=2)+10*np.arange(10)[None,:,None]).reshape(-1,100)

d.to_csv(out/'stations.csv',index=False)
d.groupby('group')[cols].mean().to_csv(out/'climate.csv')
q=d.groupby(pd.qcut(d.dtr,4,labels=['Q1','Q2','Q3','Q4']),observed=True)[['dtr','gain7','gain24','interaction']].mean()
q.to_csv(out/'quartiles.csv')
print(q.round(5))
rows=[]
for seed,y in zip(seeds+['mean'],Y):
    by=rank(y[boot])
    py=within(y)[0][perm]
    for m in metrics+['dtr_complete']:
        z=d[m].to_numpy()
        lo,hi=np.quantile((rank(z[boot])*by).sum(1),[.025,.975])
        w=within(z)[0]
        adj=w@within(y)[0]
        p=(1+(abs(py@w)>=abs(adj)-1e-12).sum())/20001
        leave=[rank(z[d.group!=g])@rank(y[d.group!=g]) for g in d.group.unique()]
        rows.append([seed,m,rank(z)@rank(y),lo,hi,adj,p,min(1,6*p) if m!='dtr_complete' else None,min(leave),max(leave),rank(z)@rank(y/d.none7.to_numpy()) if seed=='mean' else None])
res=pd.DataFrame(rows,columns='seed indicator rho lo hi adjusted_rho perm_p adjusted_p leave_min leave_max relative_rho'.split())
res.to_csv(out/'e9_associations.csv',index=False)
print(res.pivot(index='indicator',columns='seed',values='rho').round(5))
print(res.tail(7).round(5).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
ii=np.argsort(x[:,8])
for i,seed in enumerate(seeds):
    ax[0,0].scatter(np.arange(100),Y[i,ii],s=10,label=str(seed),alpha=.8,color=['#067768','#d47826','#48549f'][i])
ax[0,0].legend(frameon=False)
ax[0,0].set_xlabel('Station rank by mean interaction')
ax[0,0].set_title('A    Stability across seeds',loc='left')
for axis,m,lab,letter in zip(ax.flat[1:],['daily_amp','dtr','regularity'],['Daily amplitude (°C)','Daily range (°C)','Daily pattern correlation'],'BCD'):
    axis.scatter(d[m],d.interaction,s=16,c='#107e79',alpha=.8)
    axis.set_xlabel(lab)
    axis.set_title(letter+'    Spearman ρ = %.3f'%(rank(d[m])@rank(d.interaction.to_numpy())),loc='left')
for axis in ax.flat:
    axis.axhline(0,color='#9ba7ac',lw=.8)
    axis.set_ylabel('Interaction (°C)')
    axis.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']:fig.savefig(out/('test_e9.'+ext),dpi=240)
print('Done',flush=True)

