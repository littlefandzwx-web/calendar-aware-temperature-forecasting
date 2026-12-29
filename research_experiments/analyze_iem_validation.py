"""IEM validation analysis only. Run from project root with --save to export CSVs."""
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
    return d.iloc[:,:4],e

def intervals(times,effects):
    # Moving blocks in elapsed hours. Keep missing bins and resample the matched counts too.
    pos=((times-times[0])/pd.Timedelta(hours=1)).astype(int)
    n=int(pos[-1])+1
    grid=np.zeros((n,4))
    grid[pos,:3]=effects
    grid[pos,3]=1
    cs=np.vstack([np.zeros(4),grid.cumsum(0)])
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
            samples.append(totals[:,:3]/totals[:,3:])
        yield size,np.percentile(np.vstack(samples),[2.5,97.5],axis=0)

def main():
    records=[]; cis=[]; ab=[]
    for site in SITES:
        jobs=[(site,m,s,w,a) for m in MODELS for s in SEEDS for w in (7,24)
              for a in (['none','both','daily','annual'] if m=='lstm' else ['none','both'])]
        jobs.append((site,'persistence',0,0,'none'))
        arrays={}; ref=None
        with ThreadPoolExecutor(5) as pool:
            for job,(keys,e) in zip(jobs,pool.map(load,jobs)):
                if ref is None:
                    ref=keys
                    times=pd.DatetimeIndex(keys.origin_bin.values[::3])
                    assert times.is_monotonic_increasing and times.is_unique
                    assert np.array_equal(keys.lead,np.tile([1,2,3],len(times)))
                    assert np.array_equal(keys.origin_bin,np.repeat(keys.origin_bin.values[::3],3))
                    assert (pd.to_datetime(keys.target_bin)-pd.to_datetime(keys.origin_bin)==pd.to_timedelta(keys.lead,unit='h')).all()
                assert ref.equals(keys),job
                arrays[job[1:]]=e
        pers=arrays['persistence',0,0,'none']
        all_effects=[]
        for m in MODELS:
            series=[]
            for seed in SEEDS:
                def err(w,a):return arrays[m,seed,w,a]
                a,b,c,d=err(7,'none'),err(24,'none'),err(7,'both'),err(24,'both')
                delta=(a-b)-(c-d)
                series.append(delta.mean(1))
                for lead in range(4):
                    def avg(x):return x.mean() if lead==0 else x[:,lead-1].mean()
                    records.append([site,m,seed,lead,len(times),*map(avg,[a,b,c,d,a-b,c-d,delta,pers]),1-avg(c)/avg(pers)])
                if m=='lstm':
                    for w in [7,24]:
                        ab.append([site,seed,w,*[err(w,mode).mean() for mode in ['none','daily','annual','both']]])
            all_effects.append(np.mean(series,axis=0))
        for size,bounds in intervals(times,np.array(all_effects).T):
            for i,m in enumerate(MODELS):
                cis.append([site,m,size,5000,42,*bounds[:,i]])
        print(site,len(times),'verified',flush=True)
    df=pd.DataFrame(records,columns='station model seed lead_0_overall origins none7 none24 both7 both24 p_none p_both effect persistence skill7'.split())
    ci=pd.DataFrame(cis,columns='station model block_hours replicates rng low high'.split())
    abl=pd.DataFrame(ab,columns='station seed history none daily annual both'.split())
    overall=df[df.lead_0_overall==0]
    g=overall.groupby(['station','model'])
    summary=g.mean(numeric_only=True).drop(columns=['seed','lead_0_overall'])
    summary['seed_sd']=g.effect.std()
    summary['positive']=g.effect.apply(lambda x:(x>0).sum())
    summary=summary.join(ci[ci.block_hours==72].set_index(['station','model'])[['low','high']])
    print(summary[['p_none','p_both','effect','seed_sd','positive','low','high']].round(5).to_string())
    print(summary.groupby('model')[['none7','none24','both7','both24','effect']].mean().round(5))
    print(df.groupby(['model','lead_0_overall']).effect.mean().unstack().round(5))
    print(abl.groupby('history')[['none','daily','annual','both']].mean().round(5))
    print(abl[abl.history==7].groupby('station').mean(numeric_only=True).round(5))
    print(ci.assign(pos=ci.low>0).groupby(['model','block_hours']).pos.sum().unstack())
    print(summary[summary.skill7<0].skill7)
    if '--save' in sys.argv:
        out=ROOT/'validation_analysis'
        out.mkdir(exist_ok=True)
        for name,table in [('effects',df),('summary',summary.reset_index()),('intervals',ci),('ablation',abl)]:
            table.to_csv(out/(name+'.csv'),index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True,sharex=True)
        for ax,m,title in zip(axes,MODELS,['LSTM','TCN','KANsformer']):
            t=summary.xs(m,level='model').loc[SITES]
            y=np.arange(len(t))
            ax.axvline(0,color='#777777',ls=':',lw=1)
            ax.hlines(y,t.p_both,t.p_none,color='#a4b0ba',lw=2)
            ax.scatter(t.p_none,y,s=40,color='#b74c27',label='No calendar',zorder=3)
            ax.scatter(t.p_both,y,s=40,marker='D',color='#00796b',label='Daily + annual',zorder=4)
            ax.set_yticks(y)
            ax.set_yticklabels(SITES)
            ax.set_title(title)
            ax.set_xlim(-.023,.31)
            ax.set_xticks([0,.1,.2,.3])
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
        axes[0].invert_yaxis()
        axes[1].legend(frameon=False,loc='lower right')
        fig.suptitle('IEM validation  |  Temperature MAE with 7 h history minus MAE with 24 h history')
        fig.text(.5,.04,'Short-history penalty (°C)   ·   Average over three forecast leads and five seeds',ha='center')
        fig.tight_layout(rect=[0,.08,1,.94])
        fig.savefig(out/'penalties.png',dpi=220)
        plt.close(fig)
if __name__=='__main__':main()
