"""Rebuild all frozen hourly series in a new output folder from one or more raw roots."""
from pathlib import Path
import hashlib, argparse,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from recover import hourly
def main():
 p=argparse.ArgumentParser()
 p.add_argument('output',type=Path);p.add_argument('raw',nargs='+',type=Path)
 p.add_argument('--references',type=Path,default=Path(__file__).resolve().parent/'references')
 a=p.parse_args();a.output.mkdir(parents=True)
 m=pd.read_csv(a.references/'manifest.csv')
 roster=pd.read_csv(a.references/'stations.csv')
 assert len(m)==600 and len(roster)==roster.station.nunique()==100 and set(m.station)==set(roster.station)
 def build(s):
  parts=[];z=m[m.station==s.station].sort_values('year')
  assert z.year.tolist()==list(range(2020,2026))
  for row in z.itertuples():
   name=row.url.split('/')[-1]
   f=next((d/name for d in a.raw if (d/name).is_file()),None)
   if f is None:raise FileNotFoundError(name)
   b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==row.sha256,name
   n,h=hourly(b,s.station,row.year)
   assert n==row.reports and h.temp_c.count()==row.paired,name
   parts.append(h)
  x=pd.concat(parts).rename_axis('valid').reset_index();x.insert(0,'station',s.station)
  data=x.to_csv(index=False,float_format='%.8f',lineterminator='\n').encode()
  digest=hashlib.sha256(data).hexdigest()
  if digest==s.sha256:(a.output/(s.station+'_2020-2025.csv')).open('xb').write(data)
  return [s.station,len(parts),len(x),int(x.temp_c.count()),s.sha256,digest,'PASS' if digest==s.sha256 else 'FAIL']
 with ThreadPoolExecutor(4) as pool:
  df=pd.DataFrame(list(pool.map(build,roster.itertuples())),columns='station years hours paired expected generated status'.split())
 df.to_csv(a.output/'rebuild.csv',index=False)
 print(df.status.value_counts(),df.paired.sum())
 assert df.status.eq('PASS').all()
if __name__=='__main__':main()
