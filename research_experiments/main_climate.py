"""Foreground runner for the seven-station direct forecast study."""
import argparse
import inspect
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from audit_climate import SITES, ROOT, DATA, HERE, digest
from pilot_climate import features
from climate_zone_train import load_station, windows, scores, LSTM, TCN, ForecastModel

SEEDS = (42, 123, 2024, 2025, 2026)
OUT = ROOT / "main"


def plan(stage):
    for site, model, seed, width in itertools.product(
            SITES, ("lstm","tcn","kansformer"), SEEDS, (7,24)):
        if stage == "ablation" and model != "lstm":
            continue
        for mode in (("none","both") if stage == "main" else ("daily","annual")):
            yield site, model, seed, width, mode


def build(model, channels, width):
    if model == "kansformer":
        return ForecastModel(model, channels, width, 3, hidden=32)
    return (LSTM if model == "lstm" else TCN)(channels, 64, 3)


def check_models():
    for name, channels, width in itertools.product(("lstm","tcn","kansformer"), (2,4,6), (7,24)):
        with torch.no_grad():
            pred = build(name,channels,width).eval()(torch.zeros(2,width,channels))
        if tuple(pred.shape) != (2,3,2) or not torch.isfinite(pred).all():
            raise ValueError((name,channels,width))
    print("18 model input checks passed. No training.")


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b) for b in torch.from_numpy(x).split(128)]).numpy()


def train(model, inputs, scaled, rows, w, std, run):
    x,y = windows(inputs,scaled,rows["train"],w,3)
    vx,vy = windows(inputs,scaled,rows["val"],w,3)
    batches = DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),128,shuffle=True)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    best, epoch = float("inf"), 0
    for ep in range(1,51):
        model.train()
        for xb,yb in batches:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xb),yb)
            loss.backward()
            opt.step()
        err = scores(predict(model,vx),vy,std)["temperature_rmse"]
        if not np.isfinite(err):
            raise ValueError("Nonfinite validation error")
        print("epoch",ep,"validation RMSE",err,flush=True)
        if err < best:
            best, epoch = err, ep
            torch.save(model.state_dict(),run/"best.pth")
        if ep-epoch >= 8:
            break
    return epoch


def run_one(run, cfg, data, inputs, test):
    cal,raw,scaled,_,rows,mean,std = data
    w, seed = cfg["history"], cfg["seed"]
    part = "test" if test else "val"
    meta = run/"config.json"
    checkpoint = run/"best.pth"
    result = run/(part+".json")
    forecasts = run/(part+".csv")
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(f"Configuration changed at {run}. Use a new output version.")
    if (run/"val.json").exists():
        saved = json.loads((run/"val.json").read_text())
        if not meta.exists() or saved["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError(f"Checkpoint mismatch at {run}")
        if result.exists() and forecasts.exists() and json.loads(result.read_text())["forecast_sha256"] == digest(forecasts):
            print("Already complete")
            return
        epoch = saved["best_epoch"]
    elif test:
        raise ValueError(f"Train first: {run}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build(cfg["model"],inputs.shape[1],w)
    if not (run/"val.json").exists():
        run.mkdir(parents=True,exist_ok=True)
        meta.write_text(json.dumps(cfg,indent=2))
        epoch = train(model,inputs,scaled,rows,w,std,run)
    opts = {"weights_only":True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",**opts))
    starts = np.asarray(rows[part])
    x,y = windows(inputs,scaled,starts,w,3)
    pred = predict(model,x)
    lead = np.tile([1,2,3],len(starts))
    origin = np.repeat(starts-1,3)
    table = pd.DataFrame(dict(origin_bin=cal[origin], target_bin=cal[origin+lead], lead=lead,
                              observed_c=raw[origin+lead,0], predicted_c=pred[:,:,0].ravel()*std[0]+mean[0]))
    metrics = scores(pred,y,std)
    if not np.isclose((table.predicted_c-table.observed_c).abs().mean(),metrics["temperature_mae"],atol=1e-5):
        raise ValueError("Forecast export mismatch")
    table.to_csv(forecasts,index=False)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(best_epoch=epoch,metrics=metrics,checkpoint_sha256=digest(checkpoint),
                                   forecast_sha256=digest(forecasts)),indent=2))
    tmp.replace(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["main","ablation"])
    p.add_argument("--stations",nargs="+",choices=SITES,default=SITES)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--train",action="store_true")
    action.add_argument("--test",action="store_true",help="Explicit held-out evaluation of trained models only")
    args = p.parse_args()
    jobs = [j for j in plan(args.stage) if j[0] in args.stations and j[2] in args.seeds]
    print(args.stage,len(jobs),"configurations")
    torch.set_num_threads(4)
    if not args.train and not args.test:
        check_models()
        return
    src = pd.read_csv(ROOT/"sources.csv")
    paths = [HERE/"main_climate.py",HERE/"pilot_climate.py",HERE/"audit_climate.py",
             Path("climate_zone_train.py"),Path("baseline_models.py"),Path("experiment_model.py")]
    paths.extend(sorted(Path("src").rglob("*.py")))
    code = {str(f.relative_to(HERE) if f.is_absolute() else f).replace(chr(92),"/"):digest(f) for f in paths}
    previous = None
    for i,(site,model,seed,w,mode) in enumerate(jobs,1):
        if site != previous:
            hashes = {f.name:digest(f) for f in sorted(DATA.glob(site+"_*.csv"))}
            expected = {Path(r.file.replace(chr(92),"/")).name:r.sha256 for r in src.itertuples() if r.station==site}
            if not hashes or hashes != expected:
                raise ValueError("Source mismatch for "+site)
            base_data = load_station(DATA,site,7,3,False)
            previous = site
        cal,raw,scaled,base,rows,mean,std = base_data
        filtered = {k:[t for t in v if t>=w] for k,v in rows.items()}
        inputs,names = features(cal,base,mode)
        cfg = dict(station=site,model=model,seed=seed,history=w,mode=mode,features=names,
                   residual=False,out_steps=3,epochs=50,patience=8,batch_size=128,threads=4,
                   hidden=32 if model=="kansformer" else 64,mean=mean.tolist(),std=std.tolist(),
                   calendar="source hour bin, annual 365/366",data=hashes,code=code,
                   torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__)
        run = OUT/site/model/f"seed_{seed}"/f"in{w}_{mode}"
        print(f"[{i}/{len(jobs)}]",run,flush=True)
        run_one(run,cfg,(cal,raw,scaled,base,filtered,mean,std),inputs,args.test)


if __name__ == "__main__":
    main()
