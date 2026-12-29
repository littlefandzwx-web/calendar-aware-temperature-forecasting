"""Paired E3 validation."""
from itertools import product
import sys,io,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('research_results/v1')
SEEDS=[42,123,2024,2025,2026]
MODELS=['lstm','tcn','kansformer']
SITES='OMDB SLLP KLAX KATL BIKF EGLL WSSS'.split()

def load(job):
    site,model,seed,w,mode=job
    run=ROOT/'main'/site/model/f'seed_{seed}'/f'in{w}_{mode}'
    if model=='persistence':
        run=ROOT/'baselines'/site/model
    else:
        c=json.loads((run/'config.json').read_text())
        assert (c['station'],c['model'],c['seed'],c['history'],c['mode'])==job and not c['residual'] and c['out_steps']==3,run
    meta=json.loads((run/'val.json').read_text())
    if model!='persistence':
        assert hashlib.sha256((run/'best.pth').read_bytes()).hexdigest()==meta['checkpoint_sha256'],run
    b=(run/'val.csv').read_bytes()
    assert hashlib.sha256(b).hexdigest()==meta['forecast_sha256'],run
    d=pd.read_csv(io.BytesIO(b))
    e=np.abs(d.predicted_c.values-d.observed_c.values).reshape(-1,3)
    assert len(e)==meta['metrics']['windows'] and np.isclose(e.mean(),meta['metrics']['temperature_mae'],atol=1e-5),run
    assert np.isfinite(e).all()
    return d.iloc[:,:4],d.predicted_c.values.reshape(-1,3),c,meta

def intervals(times,effects):
    # Moving blocks in elapsed hours. Keep missing bins and resample the matched counts too.
    pos=((times-times[0])/pd.Timedelta(hours=1)).astype(int)
    n=int(pos[-1])+1
    grid=np.zeros((n,effects.shape[1]+1))
    grid[pos,:-1]=effects
    grid[pos,-1]=1
    cs=np.vstack([np.zeros(grid.shape[1]),grid.cumsum(0)])
    for size in [24,48,72,168]:
        rng=np.random.RandomState(42)
        k,r=divmod(n,size)
        samples=[]
        for _ in range(50):
            start=rng.randint(0,n-size+1,(100,k))
            totals=(cs[start+size]-cs[start]).sum(1)
            if r:
                i=rng.randint(0,n-size+1,100)
                totals+=cs[i+r]-cs[i]
            samples.append(totals[:,:-1]/totals[:, -1:])
        yield size,np.percentile(np.vstack(samples),[2.5,97.5],axis=0)


OUT=Path('research_results/e3_cross_validation_v1')
ARCH=['IEM','GHCNh']
LEADS=['avg','h1','h2','h3']
def effect(x):
    return (x[0]-x[1])-(x[2]-x[3])

def main():
    global ROOT
    OUT.mkdir(exist_ok=True)
    coverage=[]; omitted=[]; records=[]; ci=[]; sensitivity=[]; inventory=[]
    for site in SITES:
        jobs=[(site,m,k,w,a) for m,k,a,w in product(MODELS,SEEDS,['none','both'],[7,24])]
        data=[]; times=[]; targets=[]; settings={}
        for src,ROOT in zip(ARCH,[Path('research_results/v1'),Path('research_results/ghcnh_2020_2025/v1')]):
            pred=[]; ref=None
            with ThreadPoolExecutor(6) as pool:
                for job,(keys,y,c,meta) in zip(jobs,pool.map(load,jobs)):
                    if ref is None:
                        ref=keys
                        ts=pd.DatetimeIndex(keys.origin_bin.values[::3])
                        assert ts.is_monotonic_increasing and ts.is_unique
                        assert np.array_equal(keys.lead,np.tile([1,2,3],len(ts)))
                        assert np.array_equal(keys.origin_bin,np.repeat(keys.origin_bin.values[::3],3))
                        assert (pd.to_datetime(keys.target_bin)-pd.to_datetime(keys.origin_bin)==pd.to_timedelta(keys.lead,unit='h')).all()
                    assert keys.equals(ref),job
                    vals=[c[k] for k in ['features','hidden','batch_size','epochs','patience','threads','calendar']]
                    assert settings.setdefault(job,vals)==vals
                    inventory.append([src,*job,c['torch'],meta['best_epoch'],meta['checkpoint_sha256'],meta['forecast_sha256']])
                    pred.append(y)
            times.append(ts)
            targets.append(ref.observed_c.values.reshape(-1,3))
            data.append(np.array(pred).reshape(3,5,4,len(ts),3))
        common=times[0].intersection(times[1])
        ix=[ts.get_indexer(common) for ts in times]
        truth=[t[i] for t,i in zip(targets,ix)]
        for src,ts in zip(ARCH,times):
            omitted.extend((site,src,t) for t in ts.difference(common))
        diff=truth[1]-truth[0]
        coverage.append([site,len(times[0]),len(times[1]),len(common),common.min(),common.max(),np.abs(diff).mean(),diff.mean()])
        series=[]
        for a,src in enumerate(ARCH):
            ar=[]
            for m,model in enumerate(MODELS):
                pred=data[a][m][:,:,ix[a],:]
                err=np.abs(pred-truth[a])
                daily=[]
                for k,seed in enumerate(SEEDS):
                    x=err[k]
                    d=effect(x)
                    daily.append(np.column_stack((d.mean(1),d)))
                    for h,lead in enumerate(LEADS):
                        v=x.mean((1,2)) if h==0 else x[:,:,h-1].mean(1)
                        records.append([site,model,src,seed,lead,len(common),*v,v[0]-v[1],v[2]-v[3],effect(v)])
                ar.append(np.mean(daily,axis=0))
                for target,y in zip(ARCH,truth):
                    v=np.abs(pred-y).mean((0,2,3))
                    sensitivity.append([site,model,src,target,effect(v)])
            series.append(np.stack(ar,axis=1))
        series.append(series[1]-series[0])
        x=np.stack(series,axis=1).reshape(len(common),-1)
        for size,limits in intervals(common,x):
            for j,(src,model,lead) in enumerate(product(ARCH+['GHCNh-IEM'],MODELS,LEADS)):
                ci.append([site,model,src,lead,size,x[:,j].mean(),*limits[:,j]])
        print(site,len(common),'paired origins',flush=True)
    def save(rows,cols,name):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(OUT/(name+'.csv'),index=False)
        return df
    save(inventory,'archive site model seed history mode torch best_epoch checkpoint_sha256 forecast_sha256','inventory')
    print(save(coverage,'site iem ghcnh shared first last target_mae target_bias','coverage').round(4).to_string(index=False))
    save(omitted,'site present_only_in origin_bin','exclusions')
    sens=save(sensitivity,'site model archive target effect','target_sensitivity')
    d=save(records,'site model archive seed lead origins none7 none24 both7 both24 penalty_none penalty_both effect','per_seed')
    intervals_df=save(ci,'site model archive lead block_hours effect low high','intervals')
    g=d.groupby(['site','model','archive','lead'])
    s=g.mean(numeric_only=True).drop(columns='seed')
    s['seed_sd']=g.effect.std()
    s['positive']=g.effect.apply(lambda v:(v>0).sum())
    s=s.reset_index()
    s.to_csv(OUT/'station_summary.csv',index=False)
    overall=s[s.lead=='avg']
    print(overall.groupby(['model','archive'])[['none7','none24','both7','both24','penalty_none','penalty_both','effect']].mean().round(5).to_string())
    print(s.groupby(['model','archive','lead']).effect.mean().unstack().round(5))
    print(sens.groupby(['model','archive','target']).effect.mean().unstack().round(5))
    print(overall.groupby(['model','archive']).positive.sum())
    b=intervals_df[intervals_df.lead=='avg']
    print(b[b.block_hours==72].pivot(index='site',columns=['model','archive'],values='effect').round(5).to_string())
    print(b.assign(pos=b.low>0,neg=b.high<0).groupby(['model','archive','block_hours'])[['pos','neg']].sum().unstack().to_string())

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharex=True,sharey=True)
    for ax,m,title in zip(axes,MODELS,['LSTM','TCN','KANsformer']):
        ax.axvline(0,color='0.5',ls=':')
        for a,src in enumerate(ARCH):
            q=b[(b.model==m)&(b.archive==src)&(b.block_hours==72)].set_index('site').loc[SITES]
            y=np.arange(7)+.23*(a-.5)
            ax.errorbar(q.effect,y,xerr=[q.effect-q.low,q.high-q.effect],fmt=['o','D'][a],label=src,
                        color=['#006e75','#cb5521'][a],capsize=3,ms=5)
        ax.set_yticks(range(7))
        ax.set_yticklabels(SITES)
        ax.set_title(title)
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower right')
    fig.suptitle('E3 validation  |  Reduction in the 7 h vs 24 h MAE penalty (°C)')
    fig.text(.5,.025,'Matched forecast bins   /   Five seeds   /   95% paired block intervals (72 h)',ha='center')
    fig.tight_layout(rect=[0,.06,1,.95])
    fig.savefig(OUT/'effects.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    main()
