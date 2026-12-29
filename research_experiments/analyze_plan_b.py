"""E8 Plan B and E9. From project root, python research_experiments/analyze_plan_b.py"""
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import rankdata,binomtest
root=Path('data/e8_ghcnh')
r=Path('research_results')
out=r/'plan_b_analysis'
out.mkdir(exist_ok=True)
sites=pd.read_csv(root/'stations.csv',keep_default_na=False)
assert sites.station.nunique()==len(sites)==100 and (sites.groupby('group').size()==10).all()
sha=hashlib.sha256((root/'stations.csv').read_bytes()).hexdigest()
seeds=[42,123,2024]
cols=['none7','none24','both7','both24','gain7','gain24','penalty_none','penalty_both','interaction','none24_minus_both7']
metrics=['MAE','RMSE','RH_MAE','lead1','lead2','lead3']
def read(row):
    outputs=[]
    counts=set()
    code=set()
    for seed in seeds:
        vals=[]
        for mode in ('none','both'):
            for w in (7,24):
                p=r/'e8_ghcnh/v1'/row.station/'lstm'/f'seed_{seed}'/f'in{w}_{mode}'
                cfg=json.loads((p/'config.json').read_text())
                assert [cfg[k] for k in ('station','seed','model','history','mode','data','roster_sha256','out_steps','residual')]==[row.station,seed,'lstm',w,mode,row.sha256,sha,3,False]
                code.add(json.dumps(cfg['code'],sort_keys=True))
                m=json.loads((p/'val.json').read_text())['metrics']
                counts.add(m['windows'])
                vals.append([m['temperature_mae'],m['temperature_rmse'],m['humidity_mae']]+[m['per_horizon'][str(h)]['temperature_mae'] for h in [1,2,3]])
        a,b,c,d=np.array(vals)
        outputs.append(np.stack([a,b,c,d,a-c,b-d,a-b,c-d,a-b-c+d,b-c]))
    assert len(code)==len(counts)==1
    return outputs,counts.pop(),code.pop()
with ThreadPoolExecutor(10) as pool:
    data,windows,versions=zip(*pool.map(read,sites.itertuples()))
A=np.array(data)
assert A.shape==(100,3,10,6) and np.isfinite(A).all() and len(set(versions))==1
assert np.allclose(A[:,:,:,0],A[:,:,:,3:].mean(-1),atol=2e-5)
prev=pd.read_csv(r/'e9_plan_a/stations.csv').set_index('station').loc[sites.station]
assert np.allclose(A[:,0,:,0],prev[cols]) and np.array_equal(windows,prev.windows)
print('verified',sum(windows),flush=True)
sites['windows']=windows
def frame(x):
    return pd.concat([sites[['station','group','windows']],pd.DataFrame(x,columns=cols)],axis=1)
pd.concat([frame(A[:,i,:,k]).assign(seed=s,metric=m) for i,s in enumerate(seeds) for k,m in enumerate(metrics)]).to_csv(out/'per_seed.csv',index=False)
v=A[:,:,:,0]
x=v.mean(1)
d=frame(x)
d[['train','lon','lat','name','climate']]=sites[['train','lon','lat','name','climate']]
for i,c in enumerate(cols):
    d[c+'_sd']=v[:,:,i].std(1,ddof=1)
    d[c+'_wins']=(v[:,:,i]>0).sum(1)
seedrows=pd.DataFrame(v.mean(0),columns=cols,index=seeds)
seedrows['reduction_pct']=100*seedrows.interaction/seedrows.penalty_none
seedrows['positive']=(v[:,:,8]>0).sum(0)
seedrows.to_csv(out/'seed_means.csv',index_label='seed')
print(seedrows.round(6).to_string(),flush=True)
rng=np.random.default_rng(2024)
boot=np.hstack([rng.choice(ii,(20000,10)) for ii in sites.groupby('group').indices.values()])
results=[]
for k,m in enumerate(metrics):
    for j,c in enumerate(cols):
        y=A[:,:,j,k].mean(1)
        lo,hi=np.quantile(y[boot].mean(1),[.025,.975])
        results.append([m,c,y.mean(),lo,hi,A[:,:,j,k].mean(0).std(ddof=1),(y>0).sum(),(A[:,:,j,k]>0).all(1).sum(),binomtest(int((y>0).sum()),int((y!=0).sum())).pvalue if j>=4 else None])
stats=pd.DataFrame(results,columns='metric contrast mean lo hi seed_sd positive positive_all_seeds sign_p'.split())
stats.to_csv(out/'summary.csv',index=False)
print(stats[(stats.metric=='MAE')|(stats.contrast=='interaction')].round(6).to_string(index=False))
ratios=[]
for name,j,k in [('penalty_reduction',8,6),('gain7',4,0),('gain24',5,1),('cost_shorter_both',7,3),('gain7_vs_none24',9,1)]:
    ratios.append([name,100*x[:,j].mean()/x[:,k].mean(),*np.quantile(100*x[boot,j].mean(1)/x[boot,k].mean(1),[.025,.975])])
pd.DataFrame(ratios,columns=['pct','value','low','high']).to_csv(out/'ratios.csv',index=False)
print(ratios)
print(d.loc[d.interaction_wins<3,['station','group','interaction','interaction_wins']].to_string(index=False),flush=True)

n=int(52608*.7)
grid=pd.date_range('2020-01-01',periods=n,freq='h')
def harmonic(t,y):
    valid=np.isfinite(y)
    z=np.column_stack([np.ones(len(y)),np.cos(t),np.sin(t)])
    b=np.linalg.lstsq(z[valid],y[valid],rcond=None)[0]
    return np.hypot(*b[1:])

def calc(row):
    x=pd.read_csv(root/'hourly'/(row.station+'_2020-2025.csv'),nrows=n)
    assert x.station.eq(row.station).all() and pd.DatetimeIndex(x.valid).equals(grid)
    t=x.temp_c
    assert abs(t.notna().mean()-row.train)<1e-6
    local=grid+pd.Timedelta(hours=int(np.rint(row.lon/15)))
    mat=pd.Series(t.to_numpy(),index=local).groupby([local.normalize(),local.hour]).first().unstack()
    mat=mat.loc[mat.count(axis=1)>=20]
    span=mat.max(axis=1)-mat.min(axis=1)
    a=mat.sub(mat.mean(axis=1),axis=0)
    profile=a.mean(axis=0).to_numpy()
    observed=a.loc[span>0].to_numpy()
    template=np.where(np.isfinite(observed),profile,np.nan)
    template-=np.nanmean(template,axis=1)[:,None]
    reg=np.mean(np.nansum(observed*template,axis=1)/np.sqrt(np.nansum(observed**2,axis=1)*np.nansum(template**2,axis=1)))
    annual=2*np.pi*(mat.index.dayofyear.to_numpy()-1)/np.where(mat.index.is_leap_year,366,365)
    return dict(days=len(mat),dtr=span.mean(),acf24=t.autocorr(24),
        daily_amp=harmonic(np.arange(24)*2*np.pi/24,profile),
        annual_amp=harmonic(annual,mat.mean(axis=1).to_numpy()),temp_sd=t.std(),
        regularity=reg,dtr_complete=span[mat.count(axis=1)==24].mean(),
        complete_days=int((mat.count(axis=1)==24).sum()))
with ThreadPoolExecutor(4) as pool:
    f=pd.DataFrame(list(pool.map(calc,d.itertuples())))
d=pd.concat([d,f],axis=1).sort_values('group').reset_index(drop=True)
assert np.isfinite(f.to_numpy()).all()
print(grid[-1],f.min().round(4).to_dict(),flush=True)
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
assert np.allclose(f,prev[f.columns])
d.to_csv(out/'stations.csv',index=False)
d.groupby('group')[cols].mean().to_csv(out/'climate.csv')
q=d.groupby(pd.qcut(d.dtr,4,labels=['Q1','Q2','Q3','Q4']),observed=True)[['dtr','gain7','gain24','interaction']].mean()
q.to_csv(out/'quartiles.csv')
print(q.round(5))
Y=np.stack([pd.Series(v[:,i,8],index=sites.station).loc[d.station].to_numpy() for i in range(3)]+[d.interaction.to_numpy()])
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
    ax[0,0].scatter(np.arange(100),v[ii,i,8],s=10,label=str(seed),alpha=.8,color=['#067768','#d47826','#48549f'][i])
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
for ext in ['pdf','png']:fig.savefig(out/('plan_b_e9.'+ext),dpi=240)
print('Done',flush=True)
