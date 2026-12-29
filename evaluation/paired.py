from pathlib import Path
import numpy as np,pandas as pd,io,hashlib
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
x=pd.read_csv(out/'file_audit.csv').query("model in ['tcn','tcn_extended']")
def get(row):
 b=(Path(row.path)/'val.csv').read_bytes()
 assert hashlib.sha256(b).hexdigest()==row.val
 z=pd.read_csv(io.BytesIO(b))
 return [row.archive,row.station,row.model,row.seed,row.arm,z.origin_bin[::3].values,abs(z.predicted_c-z.observed_c).values.reshape(-1,3).mean(1)]
rows=[]
with ThreadPoolExecutor(6) as pool:
 for station,g in x.groupby('station'):
  fits=list(pool.map(get,g.itertuples()))
  common=set.intersection(*(set(f[-2]) for f in fits))
  for *identity,t,err in fits:rows.append([*identity,len(common),err[np.isin(t,list(common))].mean()])
d=pd.DataFrame(rows,columns='archive station model seed arm common mae'.split())
d.to_csv(out/'paired_validation.csv',index=False)
a=d.pivot(index=['archive','station','model','seed'],columns='arm',values='mae')
b=(a.in7_none-a.in24_none-a.in7_both+a.in24_both).groupby(['archive','model']).mean().unstack()
print(b.tcn_extended-b.tcn,d.groupby('station').common.first().sum())