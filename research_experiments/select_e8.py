"""Generate climate-stratified E8 candidates using local GHCNh inventories."""
import io,tarfile,json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path("data/e8_ghcnh")
CORE=['AEI0000OMDB','BLI0000SLLP','USW00023174','USW00013874','ICW00016201','UKI0000EGLL','SNI0000WSSS']
GROUPS=['Af Am','Aw','BWh BWk','BSh BSk','Csa Csb','Cfa Cwa','Cfb Cfc','Dfa Dfb','Dwa Dwb','Dfc ET']
CODES='water Af Am Aw BWh BWk BSh BSk Csa Csb Csc Cwa Cwb Cwc Cfa Cfb Cfc Dsa Dsb Dsc Dsd Dwa Dwb Dwc Dwd Dfa Dfb Dfc Dfd ET EF'.split()

def inventory(year):
    out={}
    with tarfile.open(fileobj=io.BytesIO((ROOT/f'{year}.tar.gz').read_bytes())) as tar:
        for entry in tar:
            if not entry.isfile():continue
            doc=json.load(tar.extractfile(entry))
            site=doc['stations'][0]
            fields={v['id']:v['coverage'] for v in site['dataTypes']}
            if min(fields.get('temperature',0),fields.get('dew_point_temperature',0))<90:continue
            if doc['startDate'][5:10]>'01-05' or doc['endDate'][5:10]<'12-27':continue
            lon,lat=doc['location']['coordinates'][:2]
            out[site['id']]=(lat,lon,site['name'])
    print(year,len(out),flush=True)
    return out

def make_candidates():
    inv=[inventory(y) for y in range(2020,2026)]
    image=Image.open(ROOT/'kg.tif')
    rows=[]
    for sid in sorted(set.intersection(*(set(i) for i in inv))):
        lat,lon,name=inv[-1][sid]
        if not (-85<lat<85 and -180<=lon<180):continue
        if any(abs(i[sid][0]-lat)>.1 or abs(i[sid][1]-lon)>.1 for i in inv):continue
        val=image.getpixel((int((lon+180)*image.width/360),int((1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)*image.height/2)))
        if not 1<=val<=30:continue
        code=CODES[val]
        for g in GROUPS:
            if code in g.split():
                rows.append([sid,name,lat,lon,code,g])
    df=pd.DataFrame(rows,columns=['station','name','lat','lon','climate','group'])
    print(df.groupby('group').size())
    df.to_csv(ROOT/'candidates.csv',index=False)

if __name__=='__main__':make_candidates()
