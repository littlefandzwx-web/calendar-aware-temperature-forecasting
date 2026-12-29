"""Check V6 summary data without training, checkpoints or original forecasts."""
from pathlib import Path
import numpy as np,pandas as pd
import argparse
def check(d):
 r=lambda name:pd.read_csv(d/(name+'.csv'),float_precision='round_trip')
 a,b,c,f,h=[r(n) for n in ['S1_missingness','S2_station_metadata','S3_complete_history','S4_persistence_benchmarks','S5_archive_comparison']]
 assert [len(x) for x in [a,b,c,f,h]]==[100,107,1600,96,56]
 assert b.station.nunique()==107 and set(a.station)==set(b[b.panel=='Expanded'].station)==set(c.station)
 assert (a.usable_hours+a.missing_hours==52608).all() and a.missing_hours.sum()==93433
 assert a.groupby('group').size().tolist()==[10]*10 and a.station.nunique()==100
 for prefix,n in [('train_',36825),('val_',10522),('test_',5261),('',52608)]:
  col=prefix+'missing' if prefix else 'missing_hours'
  assert np.max(abs(100*a[col]/n-a[prefix+'missing_pct']))<=5.01e-7
 assert c.seeds.eq(3).all() and c.archive.eq('GHCNh').all() and not c.duplicated(['station','group','metric','lead']).any()
 assert np.allclose(c.delta,c.none7-c.none24-c.both7+c.both24,rtol=0,atol=1e-12)
 x=c.query("metric=='MAE' and lead=='overall' and group=='A'").set_index('station')
 y=c.query("metric=='MAE' and lead=='overall' and group=='B'").set_index('station').loc[x.index]
 assert x.n_A.sum()==500596 and x.n_B.sum()==443661 and x.missing_current.sum()==3007
 rng=np.random.RandomState(2024);g=x.climate.values
 draws=np.hstack([rng.choice(np.where(g==k)[0],(20000,10)) for k in sorted(set(g))])
 for j,delta,red in [(x,.19043,95.85),(y,.18904,95.56)]:
  assert round(j.delta.mean(),5)==delta and round(100*j.delta.mean()/j.P_none.mean(),2)==red
  print('interaction, interval',j.delta.mean(),np.percentile(j.delta.values[draws].mean(1),[2.5,97.5]))
 assert f.stations.eq(100).all() and f.origins.eq(f.subset.map({'all':500596,'current_observed':497589})).all()
 assert (f.low<=f.estimate).all() and (f.estimate<=f.high).all() and not f.duplicated(['subset','metric','lead','model']).any()
 for m in ['MAE','RMSE']:
  z=f[(f.metric==m)&(f.lead=='overall')].pivot(index='model',columns='subset',values='estimate')
  assert len(z)==6 and z['all'].rank().equals(z.current_observed.rank())
 assert h.seeds.eq(5).all() and set(h.archive)=={'GHCNh','IEM'} and h.groupby('station').shared_origins.nunique().eq(1).all()
 assert h.groupby('station').shared_origins.first().sum()==35259
 assert np.allclose(h.delta,h.none7-h.none24-h.both7+h.both24,atol=1e-12,rtol=0)
 assert (h.ghcnh_id==h.station.map(b.dropna(subset=['icao']).set_index('icao').station)).all()
 val=r('paired_validation')
 assert len(val)==560 and val.groupby('station').common.nunique().eq(1).all()
 assert val.groupby('station').common.first().sum()==72015
 t=val.pivot(index=['archive','station','seed','model'],columns='arm',values='mae')
 avg=(t.in7_none-t.in24_none-t.in7_both+t.in24_both).groupby(['archive','model']).mean().unstack()
 contrast=avg.tcn_extended-avg.tcn
 assert contrast.round(4).to_dict()=={'GHCNh':.1402,'IEM':.1477}
 print('72015 shared validation pairs',contrast.to_dict())
 w=r('station_indicators').set_index('station')
 assert set(w.index)==set(x.index) and np.max(abs(w.interaction-x.delta))<1e-5
 quart=w.interaction.groupby(pd.qcut(w.dtr,4,labels=False)).mean()
 assert quart.round(4).tolist()==[.0886,.1455,.2246,.3029]
 print('DTR quartile means',quart.tolist())
 print('PASS')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent/'summaries')
 check(p.parse_args().folder)
