"""Request current IEM METAR records in a fresh folder. Not a historical query log."""
import argparse,io,subprocess,time,shutil,hashlib
from pathlib import Path
from urllib.parse import urlencode
import pandas as pd
def main():
 p=argparse.ArgumentParser();p.add_argument('destination',type=Path)
 p.add_argument('--site',choices='OMDB SLLP KLAX KATL BIKF EGLL WSSS'.split())
 p.add_argument('--year',type=int,choices=range(2020,2026))
 a=p.parse_args();dest=a.destination;dest.mkdir(parents=True)
 ref=pd.read_csv(Path(__file__).resolve().parent/'references/iem_sources.csv')
 for z in ref.itertuples():
  site=z.station;year=int(z.file[-8:-4])
  if (a.site and site!=a.site) or (a.year and year!=a.year):continue
  params=dict(station={'KLAX':'LAX','KATL':'ATL'}.get(site,site),data=['tmpf','relh'],year1=year,month1=1,day1=1,year2=year+1,month2=1,day2=1,tz='Etc/UTC',format='onlycomma',latlon='no',elev='no',missing='M',trace='T',direct='no',report_type=3)
  url='https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?'+urlencode(params,doseq=True)
  data=subprocess.check_output([shutil.which('curl'),'-fsSL','--max-time','120',url])
  df=pd.read_csv(io.BytesIO(data),na_values=['M'])
  df=df.loc[pd.to_datetime(df.valid).dt.year==year,['station','valid','tmpf','relh']].copy()
  assert len(df) and set(df.station).issubset({site,params['station']})
  df['temp_c']=(pd.to_numeric(df.tmpf,errors='coerce')-32)*5/9
  f=dest/f'{site}_{year}.csv';df.to_csv(f,index=False,mode='x')
  print(site,year,url,'original digest match',hashlib.sha256(f.read_bytes()).hexdigest()==z.sha256,flush=True)
  time.sleep(2)
if __name__=='__main__':main()
