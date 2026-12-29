from pathlib import Path
import numpy as np, pandas as pd, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from research_experiments.select_e8 import GROUPS,CORE
base=Path(__file__).resolve().parent
d=base/'references'
import sys
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True)
x=pd.read_csv(d/'stations.csv',keep_default_na=False)
assert hashlib.sha256((d/'stations.csv').read_bytes()).hexdigest()=='ea5455a7381434bd36df83b72862937da1ff210bd9cbaec3d1fa44366f83d1e2'
m=pd.read_csv(d/'manifest.csv').pivot(index='station',columns='year',values='paired').loc[x.station]
assert m.shape==(100,6) and m.notna().all().all()
hours=[36825,10522,5261]
z=x[['station','name','lat','lon','climate','group']].copy()
z['usable_hours']=m.sum(axis=1).values
z['missing_hours']=52608-z.usable_hours
z['missing_pct']=100*z.missing_hours/52608
for key,n in zip(['train','val','test'],hours):
    z[key+'_missing']=np.rint((1-x[key])*n).astype(int)
    assert np.allclose(z[key+'_missing'],(1-x[key])*n)
    z[key+'_missing_pct']=100*z[key+'_missing']/n
assert (z.train_missing+z.val_missing+z.test_missing==z.missing_hours).all()
for y in m:
    z[str(y)+'_missing_pct']=100*(1-m[y].values/(8784 if y in [2020,2024] else 8760))
z=z.sort_values(['group','station'])
z.to_csv(out/'S1_missingness.csv',index=False,float_format='%.6f',encoding='utf-8-sig')
c=pd.read_csv(base/'summaries/S2_station_metadata.csv').query("panel=='Core'")[['station','name','lat','lon','icao']]
all_sites=pd.concat([c.assign(panel='Core'),x[['station','name','lat','lon','climate','group']].assign(panel='Expanded')],ignore_index=True)
assert len(all_sites)==all_sites.station.nunique()==107 and (x.groupby('group').size()==10).all()
all_sites.to_csv(out/'S2_locations.csv',index=False,encoding='utf-8-sig')
print(c.to_string(),z.missing_hours.sum(),z.missing_pct.describe(),flush=True)
fig=plt.figure(figsize=(14,8.25))
ax=fig.add_axes([.008,.155,.984,.83])
b=Basemap(projection='robin',lon_0=0,resolution='c',ax=ax)
b.drawmapboundary(fill_color='#f5f9fc',linewidth=.8,color='#9cabb6')
b.fillcontinents(color='#dce2e6',lake_color='#f5f9fc')
b.drawcoastlines(linewidth=.4,color='#97a8b2')
b.drawcountries(color='#ffffff',linewidth=.45)
b.drawparallels(np.arange(-60,61,30),linewidth=.4,color='#aebdca',dashes=[2,3])
b.drawmeridians(np.arange(-150,151,30),linewidth=.4,color='#aebdca',dashes=[2,3])
colors=['#006b50','#69a51b','#e8750e','#a93c11','#ce3f81','#8139ae','#008da7','#2854be','#b79100','#674939']
for g,col in zip(GROUPS,colors):
    q=x[x.group==g]
    b.scatter(q.lon.values,q.lat.values,latlon=True,s=47,c=col,edgecolors='white',linewidths=.65,zorder=4)
b.scatter(c.lon.values,c.lat.values,latlon=True,s=220,c='#101827',marker='*',edgecolors='white',linewidths=.85,zorder=6)
for row in c.itertuples():
    off={'OMDB':(20,13),'SLLP':(-24,7),'BIKF':(-18,13),'EGLL':(-29,0),'WSSS':(20,-15),'KATL':(22,-9),'KLAX':(-23,-8)}
    ax.annotate(row.icao,b(row.lon,row.lat),xytext=off[row.icao],textcoords='offset points',ha='center',va='center',fontsize=10,weight='bold',color='#102131',bbox=dict(boxstyle='round,pad=.13',fc='white',ec='none',alpha=.91),arrowprops=dict(arrowstyle='-',lw=.7,color='#243548',shrinkB=6),zorder=7)
for i,g in enumerate(GROUPS):
    xx=.218+(i%5)*.157
    yy=.107-(i//5)*.056
    fig.add_artist(plt.Line2D([xx],[yy],marker='o',ms=9,color=colors[i],transform=fig.transFigure))
    fig.text(xx+.014,yy,g.replace(' ',' / '),va='center',fontsize=13,color='#18384a')
fig.text(.037,.08,'★  Core (7)',fontsize=14,weight='bold',va='center',color='#101827')
for ext in ['png','pdf']:
    fig.savefig(out/('world_map.'+ext),dpi=320)
fig.savefig(out/'preview.png',dpi=78)

import matplotlib
matplotlib.rcdefaults()
t=base/'summaries'
load=lambda name:pd.read_csv(t/(name+'.csv'))
s=load('expanded_summary').set_index(['metric','contrast'])
core=load('core_summary').query('lead==0')
assert len(core)==8 and load('core_coverage').origins.sum()==35259
assert abs(s.loc[('MAE','interaction'),'mean']-.190434)<1e-6
names={'lstm':'LSTM','kansformer':'KANsformer','tcn':'TCN','tcn_extended':'Extended TCN'}
keys=['none7','none24','both7','both24']
tab={'models':[['Archive','Model','7 N','24 N','7 C','24 C','Δ']]+[[v.archive,names[v.model]]+['%.4f'%v[c] for c in keys+['interaction']] for _,v in core.iterrows()]}
tab['main']=[['History','Calendar','MAE','RMSE','RH MAE']]+[[c[4:]+' h','Combined' if c.startswith('both') else 'None']+['%.4f'%s.loc[(m,c),'mean'] for m in ('MAE','RMSE','RH_MAE')] for c in keys]
ab=load('ablation').groupby('history')[['none','daily','annual','both']].mean()
tab['ablation']=[['History','None','Daily','Annual','Combined']]+[[str(i)+' h']+['%.4f'%a for a in row] for i,row in ab.iterrows()]
a=load('associations').query("seed=='mean'").set_index('indicator')
labels={'daily_amp':'Daily amplitude','dtr':'Daily range','regularity':'Regularity','acf24':'Lag 24 h','temp_sd':'Temp. SD','annual_amp':'Annual amp.'}
tab['assoc']=[['Indicator','ρ','95% interval','Adjusted ρ','Adjusted p']]+[[v,'%.3f'%a.loc[k,'rho'],'%.3f–%.3f'%(a.loc[k,'lo'],a.loc[k,'hi']),'%.3f'%a.loc[k,'adjusted_rho'],'%.4f'%a.loc[k,'adjusted_p']] for k,v in labels.items()]
cl=load('test_climate').merge(load('validation_climate'),on='group')
tab['zones']=[['Group','Validation Δ','Test Δ']]+[[v.group.replace(' ',' / '),'%.4f'%v.interaction_y,'%.4f'%v.interaction_x] for v in cl.itertuples()]
navy='#193650'
teal='#00786c'
orange='#ba4b1a'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9babb6','text.color':navy,'axes.labelcolor':navy})
def finish(name):
 for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=270)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(10,3),layout='constrained')
z=load('core_contrasts').pivot(index='site',columns='archive',values='extended_minus_original').sort_values('GHCNh')
for k,(col,color,mark) in enumerate([('GHCNh',teal,'o'),('IEM',orange,'D')]):
 ax.scatter(np.arange(7)+.065*(2*k-1),z[col],s=65,label=col,color=color,marker=mark,zorder=4)
ax.set_xticks(range(7),z.index)
ax.set_ylabel('Change in Δ (°C)')
ax.set_ylim(0,.28)
ax.grid(axis='y',alpha=.25)
ax.legend(loc='upper left',frameon=False,ncol=2)
finish('architecture')
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3),layout='constrained')
for n,label,col in [('none','No calendar',navy),('both','Combined',teal)]:
 v=[s.loc[('MAE',n+w),'mean'] for w in ['7','24']]
 ax.plot([0,1],v,'o-',color=col,lw=2)
 ax.text(.43,np.mean(v)+.03,label,color=col,ha='center')
ax.set(xticks=[0,1],xticklabels=['7 hours','24 hours'],ylabel='Temperature MAE (°C)',ylim=(.77,1.11),xlim=(-.15,1.15))
v=s.xs('interaction',level=1).loc[['lead1','lead2','lead3']]
bx.bar([1,2,3],v['mean'],color=teal,width=.55,yerr=[v['mean']-v.low,v.high-v['mean']],capsize=4)
bx.set(xticks=[1,2,3],xticklabels=['+1 h','+2 h','+3 h'],ylabel='Interaction Δ (°C)')
finish('panel')
st=load('station_indicators')
assert len(st)==100 and (st.interaction>0).sum()==99
fig,axes=plt.subplots(1,3,figsize=(10,3.5),sharey=True,layout='constrained')
for ax,k,label in zip(axes,['daily_amp','dtr','regularity'],['Daily amplitude (°C)','Daily range (°C)','Daily regularity']):
 ax.scatter(st[k],st.interaction,s=18,color=teal,alpha=.78,edgecolor='none')
 ax.set_xlabel(label)
 ax.set_title('ρ = %.3f'%a.loc[k,'rho'],fontsize=12)
 ax.axhline(0,color='grey',lw=.7)
axes[0].set_ylabel('Interaction Δ (°C)')
finish('cycles')
for key,rows in tab.items():
 pd.DataFrame(rows[1:],columns=rows[0]).to_csv(out/(key+'.csv'),index=False)
matplotlib.rcdefaults()
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=out
figs=p/'supplementary_figures'
figs.mkdir(exist_ok=True)
def load(s):return pd.read_csv(t/(s+'.csv'))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#98abb9','text.color':'#183247','axes.labelcolor':'#183247','pdf.fonttype':42,'svg.fonttype':'none'})
teal='#007B72';navy='#224565';orange='#bc5217'
def finish(name):
 for ext in ['svg','pdf','png']:fig.savefig(figs/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
df=load('S3_complete_history')
df=df[(df.metric=='MAE')&(df.lead=='overall')]
a=df[df.group=='A'].set_index('station')
b=df[df.group=='B'].set_index('station').loc[a.index]
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,4),layout='constrained')
ax.plot([-.03,.55],[-.03,.55],color='#8c9ca5',ls='--')
ax.scatter(a.delta,b.delta,s=22,color=teal,alpha=.8)
ax.set(xlabel='All eligible origins, Δ (°C)',ylabel='Complete histories, Δ (°C)',xlim=(-.03,.55),ylim=(-.03,.55))
ax.set_title('A    Interaction at 100 stations',loc='left')
bx.scatter(a.retained_pct,b.delta-a.delta,color=navy,s=21,alpha=.8)
bx.axhline(0,color='#899daa',ls='--')
bx.set(xlabel='Origins retained (%)',ylabel='Change in Δ, complete minus all (°C)')
bx.set_title('B    Effect of restricting histories',loc='left')
finish('S1_complete')
comp=load('baseline_comparison_summary')
methods=['ordinary','adjusted','none7','none24','both7','both24']
labels=['Persistence','Adjusted persistence','7 h, none','24 h, none','7 h, combined','24 h, combined']
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,metric in zip(axes,['MAE','RMSE']):
 z=comp[(comp.metric==metric)&(comp.lead=='overall')].set_index('model').loc[methods]
 for i,v in enumerate(z.itertuples()):
  ax.errorbar(v.estimate,i,xerr=[[v.estimate-v.low],[v.high-v.estimate]],fmt='o',capsize=4,color=[orange,orange,navy,navy,teal,teal][i])
 ax.set_yticks(range(6),labels if metric=='MAE' else ['']*6)
 ax.set_xlabel('Temperature '+metric+' (°C)')
 ax.set_ylim(5.5,-.5);ax.grid(axis='x',alpha=.25)
finish('S2_baselines')
arc=load('S5_archive_comparison')
fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained',sharex=True,sharey=True)
for ax,m,title in zip(axes.flat,['lstm','kansformer','tcn','tcn_extended'],['A    LSTM','B    KANsformer','C    Original TCN','D    Extended TCN']):
 z=arc[arc.model==m].pivot(index='station',columns='archive',values='delta')
 for i,v in enumerate(z.itertuples()):ax.plot([v.IEM,v.GHCNh],[i,i],color='#728894',lw=1.6)
 for a,col,mark in [('IEM',navy,'o'),('GHCNh',orange,'x')]:
  ax.scatter(z[a],range(7),c=col,s=41,marker=mark,label=a,zorder=4)
 ax.axvline(0,color='#adbfc8',lw=.7)
 ax.set_yticks(range(7),z.index)
 ax.set_title(title,loc='left')
 ax.tick_params(labelleft=True)
 ax.grid(axis='x',alpha=.18)
 ax.set_ylim(-.6,6.6)
axes[1,0].legend(loc='upper right',frameon=False)
fig.supxlabel('Station interaction Δ (°C)',fontsize=11)
finish('S3_archives')
print(len(list(figs.iterdir())))

