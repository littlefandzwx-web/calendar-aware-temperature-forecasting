"""TCN versus extended TCN, matched validation bins only."""
from itertools import product
import sys,io,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('research_results/v1')
SEEDS=[42,123,2024,2025,2026]
MODELS=['tcn','tcn_extended']
SITES='OMDB SLLP KLAX KATL BIKF EGLL WSSS'.split()

def load(job):
    site,model,seed,w,mode=job
    run=ROOT/('main' if model=='tcn' else 'e3b')/site/model/f'seed_{seed}'/f'in{w}_{mode}'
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


OUT=Path('research_results/e3b_comparison_v1')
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
                    assert settings.setdefault(job[2:],vals)==vals
                    assert settings.setdefault((src,job[2:]),[c['data'],c['mean'],c['std']])==[c['data'],c['mean'],c['std']]
                    if job[1]=='tcn_extended':
                        assert c['receptive_field']==27 and c['dilations']==[1,3,9] and c['padding']=='causal'
                    inventory.append([src,*job,c['torch'],meta['best_epoch'],meta['checkpoint_sha256'],meta['forecast_sha256']])
                    pred.append(y)
            times.append(ts)
            targets.append(ref.observed_c.values.reshape(-1,3))
            data.append(np.array(pred).reshape(2,5,4,len(ts),3))
        common=times[0].intersection(times[1])
        ix=[ts.get_indexer(common) for ts in times]
        truth=[t[i] for t,i in zip(targets,ix)]
        for src,ts in zip(ARCH,times):
            omitted.extend((site,src,t) for t in ts.difference(common))
        diff=truth[1]-truth[0]
        coverage.append([site,len(times[0]),len(times[1]),len(common),common.min(),common.max(),np.abs(diff).mean(),diff.mean()])
        metrics=['none7','none24','both7','both24','p_none','p_both','effect']
        # Dimensions: seed, issue time, measure, lead.
        arrays=[]
        for a,src in enumerate(ARCH):
            pair=[]
            for m,model in enumerate(MODELS):
                pred=data[a][m][:,:,ix[a],:]
                for target,y in zip(ARCH,truth):
                    sensitivity.append([site,model,src,target,effect(np.abs(pred-y).mean((0,2,3)))])
                x=np.abs(pred-truth[a]).transpose(1,0,2,3)
                z=np.stack([*x,x[0]-x[1],x[2]-x[3],effect(x)],axis=2)
                pair.append(np.concatenate([z.mean(3,keepdims=True),z],axis=3))
            arrays.append(np.stack([*pair,pair[1]-pair[0]]))
        arrays.append(arrays[1]-arrays[0])
        curves=[]; labels=[]
        for i,src in enumerate(ARCH+['GHCNh-IEM']):
            for m,model in enumerate(MODELS+['extended-original']):
                z=arrays[i][m]
                for k,seed in enumerate(SEEDS):
                    for h,lead in enumerate(LEADS):
                        records.append([site,src,model,seed,lead,len(common),*z[k,:,:,h].mean(0)])
                for j,name in enumerate(metrics):
                    if i==2 and name!='effect':continue
                    for h,lead in enumerate(LEADS):
                        if h and name!='effect':continue
                        curves.append(z[:,:,j,h].mean(0))
                        labels.append([site,src,model,name,lead])
        matrix=np.column_stack(curves)
        for size,limits in intervals(common,matrix):
            for j,label in enumerate(labels):
                ci.append([*label,size,matrix[:,j].mean(),*limits[:,j]])
        print(site,len(common),'matched',flush=True)
    def save(rows,cols,name):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(OUT/(name+'.csv'),index=False)
        return df
    save(inventory,'archive site model seed history mode torch best_epoch checkpoint_sha256 forecast_sha256','inventory')
    save(coverage,'site iem ghcnh shared first last target_mae target_bias','coverage')
    save(omitted,'site present_only_in origin_bin','exclusions')
    sens=save(sensitivity,'site model archive target effect','target_sensitivity')
    d=save(records,'site archive model seed lead origins '+' '.join(metrics),'per_seed')
    b=save(ci,'site archive model measure lead block_hours estimate low high','intervals')
    g=d.groupby(['site','archive','model','lead'])
    s=g[metrics].mean()
    s['seed_sd']=g.effect.std()
    s['positive']=g.effect.apply(lambda v:(v>0).sum())
    s=s.reset_index()
    s.to_csv(OUT/'station_summary.csv',index=False)
    w=s[s.lead=='avg']
    means=w.groupby(['archive','model'])[metrics].mean()
    means.to_csv(OUT/'archive_summary.csv')
    print(means.round(5).to_string())
    print(w[w.model=='tcn_extended'].round(5).to_string(index=False))
    print(s.groupby(['archive','model','lead']).effect.mean().unstack().round(5))
    print(sens.groupby(['archive','model','target']).effect.mean().unstack().round(5))
    q=b[(b.lead=='avg')&(b.measure=='effect')]
    print(q.assign(pos=q.low>0,neg=q.high<0).groupby(['archive','model','block_hours'])[['pos','neg']].sum().unstack().to_string())
    print(w.groupby(['archive','model']).positive.sum())
    pairs=b[(b.block_hours==72)&(b.model=='extended-original')&(b.lead=='avg')]
    print(pairs.assign(pos=pairs.low>0,neg=pairs.high<0).groupby(['archive','measure'])[['pos','neg']].sum())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharex=True,sharey=True)
    for ax,src in zip(axes,ARCH):
        ax.axvline(0,color='0.5',ls=':')
        for i,m in enumerate(MODELS):
            t=q[(q.archive==src)&(q.model==m)&(q.block_hours==72)].set_index('site').loc[SITES]
            y=np.arange(7)+.24*(i-.5)
            ax.errorbar(t.estimate,y,xerr=[t.estimate-t.low,t.high-t.estimate],fmt=['o','D'][i],
                        label=['Original TCN','TCN-Extended'][i],color=['#006e75','#bc4920'][i],capsize=3,ms=5)
        ax.set_yticks(range(7))
        ax.set_yticklabels(SITES)
        ax.set_title(src)
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('Validation  |  Reduction in the 7 h vs 24 h MAE penalty (°C)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.text(.5,.095,'Matched hourly bins   /   Five seeds   /   95% paired block intervals (72 h)',ha='center')
    fig.tight_layout(rect=[0,.125,1,.95])
    fig.savefig(OUT/'effects.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    main()
