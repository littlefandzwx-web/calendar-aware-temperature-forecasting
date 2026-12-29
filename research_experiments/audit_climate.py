"""Audit legacy files and chronological splits without inspecting test scores."""
import hashlib
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from climate_zone_train import load_station

ROOT = Path("research_results/v1")
DATA = Path("data/climate_zone")
SITES = "OMDB SLLP KLAX KATL BIKF EGLL WSSS".split()


def digest(path):
    # Preserve the pilot's original filename key and checksum for existing runs.
    if path == Path("pilot_climate.py"):
        path = HERE / path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    ROOT.mkdir(parents=True, exist_ok=True)
    inventory, coverage, sources = [], [], []
    for site in SITES:
        base = Path("climate_zone_runs") / site
        for model, w, clock, residual in itertools.product(
                ["lstm", "tcn", "kansformer", "xgboost"], [7, 12, 24, 48], ["no", "yes"], ["no", "yes"]):
            run = base / f"{model}_in{w}_out3_time{clock}_residual{residual}"
            names = {p.name for p in run.iterdir()} if run.is_dir() else set()
            weights = "models.joblib" if model == "xgboost" else "best.pth"
            missing = sorted({"results.json", "config.json", weights} - names)
            inventory.append(dict(station=site, run=run.name, missing=" ".join(missing),
                                  artifacts=" ".join(sorted(names)), complete_files=not missing))
        frames = []
        for path in sorted(DATA.glob(site + "_*.csv")):
            frames.append(pd.read_csv(path, usecols=["station","valid"]))
            sources.append(dict(station=site, file=str(path), sha256=digest(path)))
        ts = pd.to_datetime(pd.concat(frames).valid, errors="coerce")
        hours = ts.dt.floor("h")
        cal, raw, scaled, inputs, rows, mean, std = load_station(DATA, site, 7, 3, True)
        n = len(cal)
        tr, va = int(.7*n), int(.9*n)
        assert np.allclose(mean, np.nanmean(raw[:tr], axis=0))
        assert np.allclose(std, np.nanstd(raw[:tr], axis=0))
        assert inputs.shape == (n, 6)
        for part, a, b in [("train",0,tr), ("val",tr,va), ("test",va,n)]:
            ok = np.isfinite(raw[a:b]).all(axis=1)
            gaps = np.diff(np.r_[-1, np.flatnonzero(ok), b-a])-1
            mask = hours.between(cal[a],cal[b-1])
            record = dict(station=site, partition=part, start=cal[a], end=cal[b-1],
                          hours=b-a, valid_hours=ok.sum(), largest_gap=gaps.max(),
                          duplicates=hours[mask].duplicated().sum(), off_hour=(ts[mask]!=hours[mask]).sum(),
                          temp_missing=np.isnan(raw[a:b,0]).sum(), rh_missing=np.isnan(raw[a:b,1]).sum(),
                          train_mean=mean.tolist(), train_std=std.tolist())
            for w in (1,2,3,4,6,7,9,12,18,24,36,48):
                starts = np.flatnonzero(ok[:-2] & ok[1:-1] & ok[2:])+a
                starts = starts[starts>=w]
                record[f"windows_{w}"] = len(starts)
                if w == 7:
                    assert starts.tolist() == rows[part]
                    record["first_origin_bin"] = cal[starts[0]-1]
                    record["last_origin_bin"] = cal[starts[-1]-1]
            coverage.append(record)
        print(site, "audited", flush=True)
    for name, records in [("inventory",inventory),("station_coverage",coverage),("sources",sources)]:
        pd.DataFrame(records).to_csv(ROOT / (name+".csv"), index=False)
    print(pd.DataFrame(inventory).groupby("station").complete_files.sum())


if __name__ == "__main__":
    audit()

