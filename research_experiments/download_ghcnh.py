"""Fetch annual GHCNh PSV, store losslessly compressed originals with coverage and hashes."""
import csv, datetime, gzip, hashlib, shutil, subprocess, concurrent.futures, tempfile, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'data'/'climate_zone_ghcnh'
IDS=dict(OMDB='AEI0000OMDB', SLLP='BLI0000SLLP', KLAX='USW00023174',
         KATL='USW00013874', BIKF='ICW00016201', EGLL='UKI0000EGLL', WSSS='SNI0000WSSS')
BASE='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year'
CACHE=Path(tempfile.gettempdir())/'temperature_ghcnh_2020_2025'
def fetch(job):
    site,y=job
    station=IDS[site]
    name=f'GHCNh_{station}_{y}.psv'
    url=f'{BASE}/{y}/psv/{name}'
    path=ROOT/site/(name+'.gz')
    tmp=CACHE/name
    try:
        if path.exists():
            data=gzip.decompress(path.read_bytes())
        else:
            if not tmp.exists():
                download=tmp.with_suffix('.download')
                headers=subprocess.check_output([shutil.which('curl'),'-fsSL','--connect-timeout','25','--max-time','360','--retry','2','-D','-','-o',str(download),url])
                data=download.read_bytes()
                etag=re.findall(br'(?i)etag: *"([0-9a-f]{32})"',headers)
                if etag and hashlib.md5(data).hexdigest().encode()!=etag[-1]:
                    raise ValueError('NOAA ETag mismatch')
                download.replace(tmp)
            data=tmp.read_bytes()
        lines=data.splitlines()
        if len(lines)<2 or not lines[0].startswith(b'STATION|') or b'|temperature|' not in lines[0]:
            raise ValueError('Invalid PSV')
        times=[]
        for row in lines[1:]:
            if not row.strip():continue
            sid,_,date,yr,m,d,h,minute,_=row.split(b'|',8)
            if sid.strip(b'"')!=station.encode() or int(yr)!=y:raise ValueError(repr(row[:100]))
            times.append(f'{y}-{int(m):02}-{int(d):02} {int(h):02}:{int(minute):02}')
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            part=path.with_suffix('.tmp')
            part.write_bytes(gzip.compress(data,compresslevel=4,mtime=0))
            if gzip.decompress(part.read_bytes())!=data:raise ValueError('Write mismatch')
            part.replace(path)
        if tmp.exists():tmp.unlink()
        rec=[site,y,station,url,datetime.datetime.fromtimestamp(path.stat().st_mtime,datetime.timezone.utc).isoformat(),len(data),hashlib.sha256(data).hexdigest(),len(times),min(times),max(times),len(set(t[:13] for t in times)),len(set(t[:7] for t in times)),'OK']
        print(site,y,rec[7:],flush=True)
        return rec
    except Exception as e:
        print(site,y,str(e)[:200],flush=True)
        return [site,y,station,url]+['']*8+[str(e)]
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        rows=list(pool.map(fetch,[(s,y) for y in reversed(range(2020,2026)) for s in IDS]))
    with (ROOT/'manifest.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow('site year station url saved_utc bytes raw_sha256 reports first last hours months status'.split())
        w.writerows(rows)
    print('Verified files',sum(r[-1]=='OK' for r in rows))
    raise SystemExit(int(any(r[-1]!='OK' for r in rows)))
