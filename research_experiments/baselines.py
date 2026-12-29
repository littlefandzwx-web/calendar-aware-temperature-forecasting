"""E5 direct temperature baselines. No fitting unless --train is specified."""
import argparse
import os
import sys
from pathlib import Path
import json

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from audit_climate import DATA, ROOT, SITES, HERE, digest
from pilot_climate import features, MODES
from climate_zone_train import load_station, windows

SEEDS = (42, 123, 2024, 2025, 2026)
OUT = ROOT / "baselines"
XGB = dict(n_estimators=100, max_depth=4, learning_rate=.05, subsample=.8,
           colsample_bytree=.5, objective="reg:squarederror")


def plan():
    yield "persistence", 0, "none", None
    for w in (7, 24):
        for mode in MODES:
            yield "ridge", w, mode, None
        for mode in ("none", "both"):
            for seed in SEEDS:
                yield "xgboost", w, mode, seed


def persistence(raw, starts):
    # Use the last actual measurement, including across gaps in input history.
    last = pd.Series(raw[:,0]).ffill().to_numpy()[starts-1]
    return np.repeat(last[:,None], 3, axis=1)


def export(run, part, cal, raw, starts, pred, model_hash):
    origin = np.repeat(starts-1, 3)
    lead = np.tile([1,2,3], len(starts))
    obs = raw[origin+lead,0].reshape(-1,3)
    if pred.shape != obs.shape or not np.isfinite(pred-obs).all():
        raise ValueError(f"Invalid predictions at {run}")
    err = np.abs(pred-obs)
    table = pd.DataFrame(dict(origin_bin=cal[origin], target_bin=cal[origin+lead], lead=lead,
                              observed_c=obs.ravel(), predicted_c=pred.ravel()))
    csv = run/(part+".csv")
    table.to_csv(csv,index=False)
    metrics = dict(windows=len(starts), temperature_mae=float(err.mean()),
                   per_horizon={str(i+1):dict(temperature_mae=float(v)) for i,v in enumerate(err.mean(axis=0))})
    tmp = run/(part+".tmp")
    tmp.write_text(json.dumps(dict(metrics=metrics, forecast_sha256=digest(csv),
                                   checkpoint_sha256=model_hash),indent=2))
    tmp.replace(run/(part+".json"))
    print(part,"MAE",metrics["temperature_mae"],flush=True)


def evaluate(run, cfg, data, inputs, part):
    import joblib
    cal,raw,scaled,_,rows,mean,std = data
    model,w = cfg["model"],cfg["history"]
    meta = run/"config.json"
    checkpoint = run/"model.joblib"
    trained = run/"val.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(f"Configuration mismatch at {run}")
    if part == "test" and not trained.exists():
        raise ValueError(f"Train first: {run}")
    model_hash = None
    if trained.exists():
        if not meta.exists():
            raise ValueError(f"Missing configuration at {run}")
        if model != "persistence":
            model_hash = digest(checkpoint)
        if json.loads(trained.read_text())["checkpoint_sha256"] != model_hash:
            raise ValueError(f"Checkpoint mismatch at {run}")
        result = run/(part+".json")
        csv = run/(part+".csv")
        if result.exists() and csv.exists():
            record = json.loads(result.read_text())
            if record["checkpoint_sha256"] == model_hash and record["forecast_sha256"] == digest(csv):
                print("Already complete")
                return
    else:
        run.mkdir(parents=True,exist_ok=True)
        meta.write_text(json.dumps(cfg,indent=2))
    starts = np.asarray(rows[part])
    if model == "persistence":
        pred = persistence(raw,starts)
    else:
        if trained.exists():
            estimators = joblib.load(checkpoint)
        else:
            train = [t for t in rows["train"] if t>=w]
            x,y = windows(inputs,scaled,train,w,3)
            x = x.reshape(len(x),-1)
            if model == "ridge":
                from sklearn.linear_model import Ridge
                estimators = Ridge(**cfg["params"]).fit(x,y[:,:,0])
            else:
                from xgboost import XGBRegressor
                estimators = [XGBRegressor(**cfg["params"]).fit(x,y[:,h,0]) for h in range(3)]
            joblib.dump(estimators,checkpoint)
            model_hash = digest(checkpoint)
        vx,_ = windows(inputs,scaled,starts,w,3)
        vx = vx.reshape(len(vx),-1)
        z = (estimators.predict(vx) if model == "ridge" else
             np.column_stack([m.predict(vx) for m in estimators]))
        pred = z*std[0]+mean[0]
    export(run,part,cal,raw,starts,pred,model_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations",nargs="+",choices=SITES,default=SITES)
    parser.add_argument("--threads",type=int,default=1,help="XGBoost threads")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train",action="store_true")
    group.add_argument("--test",action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if (args.train or args.test) and sys.platform != "linux":
        parser.error("Run on the Linux server")
    import joblib, sklearn, xgboost
    sites = [s for s in SITES if s in args.stations]
    jobs = list(plan())
    print(len(sites)*len(jobs),"configurations",flush=True)
    src = pd.read_csv(ROOT/"sources.csv")
    code = {p.name:digest(p) for p in (Path(__file__), HERE/"pilot_climate.py",
                                      HERE/"audit_climate.py",Path("climate_zone_train.py"))}
    versions = dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                    xgboost=xgboost.__version__,joblib=joblib.__version__)
    print(versions)
    for site in sites:
        hashes = {p.name:digest(p) for p in sorted(DATA.glob(site+"_*.csv"))}
        expected = {Path(r.file.replace(chr(92),"/")).name:r.sha256 for r in src.itertuples() if r.station==site}
        if not hashes or hashes != expected:
            raise ValueError("Source mismatch for "+site)
        data = load_station(DATA,site,7,3,False)
        cal,raw,scaled,base,rows,mean,std = data
        modes = {m:features(cal,base,m) for m in MODES}
        if not rows["val"] or not np.isfinite(persistence(raw,np.asarray(rows["val"]))).all():
            raise ValueError("Missing validation history for "+site)
        print(site,len(rows["val"]),"validation origins")
        if not (args.train or args.test):
            continue
        for model,w,mode,seed in jobs:
            run = OUT/site/model
            params = {}
            inputs,names = modes[mode]
            if model == "xgboost":
                params = dict(XGB,random_state=seed,n_jobs=args.threads)
                run = run/f"seed_{seed}"
            elif model == "ridge":
                params = dict(alpha=1.0)
            if w:
                run = run/f"in{w}_{mode}"
            cfg = dict(station=site,model=model,history=w or None,mode=mode,seed=seed,
                       features=names if w else ["last_observed_temp_c"],params=params,
                       data=hashes,code=code,versions=versions,mean=mean.tolist(),std=std.tolist(),
                       out_steps=3,residual=False,target="temperature")
            print(run,flush=True)
            evaluate(run,cfg,data,inputs,"test" if args.test else "val")
    if not (args.train or args.test):
        print("Preflight passed. No models fitted.")


if __name__ == "__main__":
    main()
