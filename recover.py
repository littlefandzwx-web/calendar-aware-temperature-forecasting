"""Recover missing selected station-years into a new quarantine folder."""
from pathlib import Path
import argparse,hashlib,csv,subprocess,shutil,datetime,io
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np, pyarrow.parquet as pq
def hourly(b,sid,year):
 x=pq.read_table(io.BytesIO(b),columns=['STATION','DATE','temperature','dew_point_temperature','temperature_Quality_Code','dew_point_temperature_Quality_Code'],use_threads=False).to_pandas()
 t=x.temperature;d=x.dew_point_temperature;ts=pd.to_datetime(x.DATE)
 if not (x.STATION.eq(sid)&ts.dt.year.eq(year)).all():raise ValueError('station or year')
 k=x.temperature_Quality_Code.isin(['1','5'])&x.dew_point_temperature_Quality_Code.isin(['1','5'])&t.between(-90,60)&d.between(-110,60)&d.le(t)
 z=pd.DataFrame(dict(valid=ts[k],temp_c=t[k],relh=100*np.exp(17.67*(d[k]/(d[k]+243.5)-t[k]/(t[k]+243.5))))).sort_values('valid',kind='stable')
 z.valid=z.valid.dt.floor('h')
 return len(x),z.drop_duplicates('valid',keep='last').set_index('valid').reindex(pd.date_range(f'{year}-01-01',f'{year}-12-31 23:00',freq='h'))
def main():
 p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--manifest',type=Path,default=Path('data/e8_ghcnh/manifest.csv'));p.add_argument('--all',action='store_true')
 a=p.parse_args();D=Path('data/e8_ghcnh');dest=a.destination;dest.mkdir(parents=True)
 jobs=[]
 for row in pd.read_csv(a.manifest).itertuples():
  url=f'https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/{row.year}/parquet/GHCNh_{row.station}_{row.year}.parquet'
  assert row.url==url and row.station.replace('-','').isalnum()
  if a.all or not (D/'raw'/url.split('/')[-1]).is_file():jobs.append(row)
 print(len(jobs),'requests')
 def get(r):
  f=dest/r.url.split('/')[-1];result=[r.station,r.year,r.url,r.sha256,datetime.datetime.now(datetime.timezone.utc).isoformat()]
  try:
   run=subprocess.run([shutil.which('curl'),'-fLsS','--proto','=https','--connect-timeout','12','--max-time','60','--retry','2','--retry-delay','2',r.url],capture_output=True)
   if run.returncode:raise ValueError(run.stderr.decode(errors='replace')[-220:])
   b=run.stdout;digest=hashlib.sha256(b).hexdigest()
   n,z=hourly(b,r.station,r.year)
   with f.open('xb') as stream:stream.write(b)
   h=D/'hourly'/f'{r.station}_2020-2025.csv';diff='';maxdiff=''
   if h.exists():
    old=pd.read_csv(h,index_col='valid',parse_dates=['valid']).loc[z.index,['temp_c','relh']]
    err=abs(old.to_numpy()-z.to_numpy())
    diff=int((~np.isclose(old,z,equal_nan=True,rtol=0,atol=5.01e-9)).any(1).sum());maxdiff=np.nanmax(err)
   return result+[digest,n-r.reports,int(z.temp_c.count()-r.paired),diff,maxdiff,'PASS' if digest==r.sha256 and diff in ('',0) else 'FAIL','']
  except Exception as exc:return result+['','','','','','UNVERIFIABLE',str(exc).replace('\n',' ')]
 with (dest/'recovery.csv').open('x',newline='',encoding='utf8') as stream,ThreadPoolExecutor(4) as pool:
  w=csv.writer(stream);w.writerow('station year url original_sha256 retrieved_utc recovered_sha256 reports_change pairs_change hourly_differences max_abs_difference status error'.split())
  for i,res in enumerate(pool.map(get,jobs)):
   w.writerow(res);stream.flush()
   if i%20==0:print(i,res[-2:])
 print(pd.read_csv(dest/'recovery.csv').status.value_counts())
if __name__=='__main__':main()
