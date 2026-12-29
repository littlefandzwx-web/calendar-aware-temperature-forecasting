"""NOAA GHCNh entry point for E2-E5. Run from the repository root."""
import argparse
import gzip
from download_ghcnh import IDS
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

RAW = Path("data/climate_zone_ghcnh")
SITES = "OMDB SLLP KLAX KATL BIKF EGLL WSSS".split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hourly(path, site, year):
    columns = dict(STATION="station", DATE="timestamp_utc", temperature="temperature_C",
                   dew_point_temperature="dewpoint_C", temperature_Quality_Code="temp_qc",
                   dew_point_temperature_Quality_Code="dewpoint_qc",temperature_Report_Type="report_type")
    df = pd.read_csv(path,sep="|",dtype=str,usecols=list(columns)).rename(columns=columns)
    if df.empty or not df.station.eq(IDS[site]).all():
        raise ValueError(f"Unexpected station in {path}")
    ts = pd.to_datetime(df.timestamp_utc, format="%Y-%m-%dT%H:%M:%S", errors="raise")
    if not ts.dt.year.eq(year).all():
        raise ValueError(f"Unexpected year in {path}")
    t = pd.to_numeric(df.temperature_C, errors="coerce")
    td = pd.to_numeric(df.dewpoint_C, errors="coerce")
    qc = df.temp_qc.isin(["1","5"]) & df.dewpoint_qc.isin(["1","5"])
    good = qc & t.between(-90,60) & td.between(-110,60) & td.le(t)
    if not good.any():
        raise ValueError(f"No valid pairs in {path}")
    # Saturation vapor pressure ratio over water, temperatures in Celsius.
    temp, dew = t[good], td[good]
    rh = 100*np.exp(17.67*(dew/(dew+243.5)-temp/(temp+243.5)))
    x = pd.DataFrame(dict(observed_utc=ts[good],temp_c=temp,relh=rh,
                          report_type=df.report_type[good]))
    # Same hour bins as IEM. Issue time is after bin close, never its left edge.
    x["valid"] = x.observed_utc.dt.floor("h")
    x = x.sort_values("observed_utc",kind="mergesort").drop_duplicates("valid",keep="last")
    grid = pd.date_range(f"{year}-01-01",f"{year}-12-31 23:00",freq="h",name="valid")
    stats = dict(station=site,year=year,source=str(path),sha256=sha(path),reports=len(df),
                 rejected_qc=int((~qc).sum()),rejected_values=int((qc & ~good).sum()),
                 duplicate_reports=int(good.sum()-len(x)),hours=len(grid),paired=len(x),
                 missing=len(grid)-len(x))
    x = x.set_index("valid").reindex(grid).reset_index()
    x.insert(0,"station",site)
    return x,stats


def inputs(first,last):
    manifest = pd.read_csv(RAW/"manifest.csv")
    for s in SITES:
        for year in range(first,last+1):
            path = RAW/s/f"GHCNh_{IDS[s]}_{year}.psv.gz"
            entry = manifest[(manifest.site==s)&(manifest.year==year)&(manifest.status=="OK")]
            if len(entry)!=1 or not path.is_file():
                raise SystemExit(f"Missing or ambiguous station year: {path}")
            yield s,year,path


def prepare(root, files):
    if root.exists() and (root/"protocol.json").exists():
        return
    if root.exists():
        raise SystemExit(f"{root} exists. Use check or choose a new --version.")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(root.parent)) as tmp:
        stage = Path(tmp)/"stage"
        data = stage/"hourly"
        data.mkdir(parents=True)
        sources,stats,coverage = [],[],[]
        manifest = pd.read_csv(RAW/"manifest.csv").set_index(["site","year"])
        for site in SITES:
            blocks = []
            for s,y,path in files:
                if s!=site:
                    continue
                with gzip.open(path,"rb") as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=manifest.loc[(s,y),"raw_sha256"]:
                        raise ValueError(f"Raw hash mismatch: {path}")
                frame,record = hourly(path,s,y)
                dest = data/f"{site}_{y}.csv"
                frame.to_csv(dest,index=False,float_format="%.8f")
                sources.append(dict(station=s,file=str(root/"hourly"/dest.name),sha256=sha(dest)))
                stats.append(record)
                blocks.append(frame)
            df = pd.concat(blocks,ignore_index=True)
            n = len(df)
            for part,a,b in [("train",0,int(.7*n)),("val",int(.7*n),int(.9*n)),("test",int(.9*n),n)]:
                ok = df.temp_c.iloc[a:b].notna().to_numpy()
                starts = np.flatnonzero(ok[:-2]&ok[1:-1]&ok[2:])+a
                row = dict(station=site,partition=part,start=df.valid.iloc[a],end=df.valid.iloc[b-1],
                           hours=b-a,valid_hours=int(ok.sum()),
                           largest_gap=int(np.diff(np.r_[-1,np.flatnonzero(ok),b-a]).max()-1))
                for w in (1,2,3,4,6,7,9,12,18,24,36,48):
                    row[f"windows_{w}"] = int((starts>=w).sum())
                if not row["windows_48"]:
                    raise ValueError(f"No usable windows for {site} {part}")
                coverage.append(row)
            print(site,"paired hours",df.temp_c.count(),"/",n,flush=True)
        for name,records in [("sources",sources),("noaa_sources",stats),("station_coverage",coverage)]:
            pd.DataFrame(records).to_csv(stage/(name+".csv"),index=False)
        (stage/"protocol.json").write_text(json.dumps(dict(source="NOAA GHCNh",qc=["1","5"],
            humidity="100 exp(17.67 (Td/(Td+243.5) - T/(T+243.5)))",clock="UTC hour bins",
            selection="latest valid pair in bin, last source row breaks exact ties",
            split=[.7,.2,.1],runner_sha256=sha(Path(__file__))),indent=2))
        stage.rename(root)


def check(root,files):
    if not (root/"protocol.json").exists():
        raise SystemExit(f"Prepare {root} first")
    protocol = json.loads((root/"protocol.json").read_text())
    if sha(Path(__file__)) != protocol["runner_sha256"]:
        raise SystemExit("NOAA runner changed. Use a new --version.")
    for name,paths in [("noaa_sources",[p for s,y,p in files]),
                       ("sources",[root/"hourly"/f"{s}_{y}.csv" for s,y,p in files])]:
        saved = pd.read_csv(root/(name+".csv"))
        if len(saved)!=len(paths) or any(sha(p)!=h for p,h in zip(paths,saved.sha256)):
            raise SystemExit(f"Changed input: {name}. Use a new --version.")
    print("NOAA inputs verified",root,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years",nargs=2,type=int,default=[2020,2025],metavar=("FIRST","LAST"))
    parser.add_argument("--version",type=int,default=1)
    parser.add_argument("stage",choices=["prepare","check","pilot","check-pilot","main","ablation","baselines"])
    parser.add_argument("options",nargs=argparse.REMAINDER)
    a = parser.parse_args()
    lo,hi = a.years
    if not 1900<=lo<=hi<=2100 or a.version<1:
        parser.error("Invalid year range or version")
    if a.options and a.stage in ("prepare","check","check-pilot"):
        parser.error("Put --years and --version before the stage")
    root = Path("research_results")/f"ghcnh_{lo}_{hi}"/f"v{a.version}"
    files = list(inputs(lo,hi))
    if a.stage=="prepare":
        prepare(root,files)
    check(root,files)
    if a.stage in ("prepare","check"):
        return
    if sys.platform!="linux":
        parser.error("Use the Linux server for experiments")
    # Bind paths before importing any runner. Keep IEM source hashes unchanged.
    import audit_climate as audit
    audit.DATA, audit.ROOT = root/"hourly",root
    sys.argv = [sys.argv[0]]+a.options
    if a.stage=="pilot":
        import pilot_climate as runner
    elif a.stage=="check-pilot":
        import check_pilot as runner
        runner.ROOT = root/"pilot"/"seed_42"
    elif a.stage=="baselines":
        import baselines as runner
    else:
        import main_climate as runner
        sys.argv.insert(1,a.stage)
    runner.main()


if __name__=="__main__":
    main()
