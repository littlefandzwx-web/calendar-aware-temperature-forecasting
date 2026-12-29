"""E8 raw archive, screening and hourly preparation. No training."""
from concurrent.futures import ThreadPoolExecutor
import io,hashlib,subprocess,datetime,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from select_e8 import ROOT,CORE,GROUPS
BASE='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year'

def sha(b):return hashlib.sha256(b).hexdigest()
def store(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)

def download(job):
    sid,y=job
    name=f'GHCNh_{sid}_{y}.parquet'
    url=f'{BASE}/{y}/parquet/{name}'
    p=ROOT/'raw'/name
    if p.exists():b=p.read_bytes()
    else:
        for attempt in range(3):
            try:
                b=subprocess.check_output([shutil.which("curl"),'-fsSL','--connect-timeout','15','--max-time','65',url])
                if b[:4]!=b'PAR1' or b[-4:]!=b'PAR1':raise ValueError('Incomplete parquet')
                break
            except Exception:
                if attempt==2:raise
    cols=['STATION','DATE','temperature','dew_point_temperature','temperature_Quality_Code','dew_point_temperature_Quality_Code']
    df=pq.read_table(io.BytesIO(b),columns=cols,use_threads=False).to_pandas()
    ts=pd.to_datetime(df.DATE,errors='raise')
    if not (df.STATION.eq(sid)&ts.dt.year.eq(y)).all():raise ValueError(name)
    if not p.exists():store(p,b)
    t,td=df.temperature,df.dew_point_temperature
    ok=df.temperature_Quality_Code.isin(['1','5']) & df.dew_point_temperature_Quality_Code.isin(['1','5'])
    ok &= t.between(-90,60)&td.between(-110,60)&td.le(t)
    rh=100*np.exp(17.67*(td[ok]/(td[ok]+243.5)-t[ok]/(t[ok]+243.5)))
    x=pd.DataFrame(dict(valid=ts[ok],temp_c=t[ok],relh=rh))
    x=x.sort_values('valid',kind='mergesort')
    x.valid=x.valid.dt.floor('h')
    x=x.drop_duplicates('valid',keep='last').set_index('valid')
    grid=pd.date_range(f'{y}-01-01',f'{y}-12-31 23:00',freq='h',name='valid')
    record=dict(station=sid,year=y,reports=len(df),paired=len(x),fraction=len(x)/len(grid),url=url,sha256=sha(b),
                saved_utc=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat())
    return x.reindex(grid),record

def xyz(lat,lon):
    p,l=np.radians(lat),np.radians(lon)
    return np.column_stack((np.cos(p)*np.cos(l),np.cos(p)*np.sin(l),np.sin(p)))

def main():
    if (ROOT/'stations.csv').exists():raise SystemExit('Panel already frozen')
    for sub in ['raw','hourly','audit']:(ROOT/sub).mkdir(exist_ok=True)
    df=pd.read_csv(ROOT/'candidates.csv',keep_default_na=False)
    df=df[~df.station.isin(CORE)].reset_index(drop=True)
    cores=[line.split()[1:3] for line in Path('data/climate_zone_ghcnh/stations.txt').read_text(errors='ignore').splitlines() if line[:11] in CORE]
    assert len(cores)==7
    v=xyz(df.lat,df.lon)
    distance=np.full(len(df),13000.)
    def exclude(point):
        np.minimum(distance,12742*np.arcsin(np.minimum(1,np.linalg.norm(v-point,axis=1)/2)),out=distance)
    for point in xyz(*np.array(cores,float).T):exclude(point)
    accepted=[]; rejected=[]; errors=[]; meta=[]; missing={g:10 for g in GROUPS}
    with ThreadPoolExecutor(12) as pool:
        while sum(missing.values()):
            batch=[]
            for _ in range(max(missing.values())):
                for g in sorted(GROUPS,key=lambda g:(df.group==g).sum()):
                    if sum(row.group==g for row in batch)>=missing[g]:continue
                    eligible=np.where((df.group==g)&(distance>=100))[0]
                    if len(eligible)==0:continue
                    i=eligible[distance[eligible].argmax()]
                    batch.append(df.iloc[i]);exclude(v[i])
            if not batch:
                print('No remaining spaced candidates',missing)
                break
            print('Screening',len(batch),'stations',flush=True)
            def submit(row):
                return [pool.submit(download,(row.station,y)) for y in range(2020,2026)]
            tasks=[submit(row) for row in batch]
            for row,futures in zip(batch,tasks):
                sid=row.station
                try:
                    years=[f.result() for f in futures]
                except Exception as exc:
                    errors.append([sid,str(exc)])
                    print('Failed',sid,exc,flush=True)
                    continue
                x=pd.concat([a for a,b in years]).reset_index()
                x.insert(0,'station',sid)
                records=[b for a,b in years]
                pd.DataFrame(records).to_csv(ROOT/'audit'/f'{sid}.csv',index=False)
                minimum=min(b['fraction'] for b in records)
                n=len(x);tr=int(n*.7);va=int(n*.9)
                parts=[x.temp_c.iloc[a:b].notna().mean() for a,b in [(0,tr),(tr,va),(va,n)]]
                if min(minimum,*parts)<.90:
                    print('Coverage',sid,round(minimum,3),flush=True)
                    rejected.append([sid,minimum,*parts])
                    continue
                dest=ROOT/'hourly'/f'{sid}_2020-2025.csv'
                content=x.to_csv(index=False,float_format='%.8f',lineterminator='\n').encode()
                store(dest,content)
                accepted.append(dict(**row.to_dict(),min_year=minimum,train=parts[0],val=parts[1],test=parts[2],sha256=sha(content)))
                missing[row.group]-=1
                meta.extend(records)
                print(len(accepted),sid,row.climate,round(minimum,3),flush=True)
            pd.DataFrame(errors,columns=['station','error']).to_csv(ROOT/'errors.csv',index=False)
            pd.DataFrame(rejected,columns=['station','min_year','train','val','test']).to_csv(ROOT/'excluded.csv',index=False)
            pd.DataFrame(accepted).to_csv(ROOT/'progress.csv',index=False)
            if len(errors)>20:break
    if len(accepted)!=100:raise SystemExit(str(missing))
    pd.DataFrame(meta).to_csv(ROOT/'manifest.csv',index=False)
    pd.DataFrame(accepted).to_csv(ROOT/'stations.csv',index=False)
    print('Ready',len(accepted))

if __name__=='__main__':main()

