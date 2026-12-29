"""Direct LSTM pilot. Default is a one-epoch smoke test. Use --full for all 144 fits."""
import argparse
import inspect
import sys
from datetime import datetime
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from audit_climate import DATA, ROOT, digest
from climate_zone_train import load_station, windows, scores, LSTM

MODES = ("none", "daily", "annual", "both")
WIDTHS = (1,2,3,4,6,7,9,12,18,24,36,48)


def features(cal, base, mode):
    columns = {"temp_scaled":base[:,0], "rh_scaled":base[:,1]}
    if mode in ("daily", "both"):
        phase = 2*np.pi*cal.hour.to_numpy()/24
        columns.update(hour_sin=np.sin(phase), hour_cos=np.cos(phase))
    if mode in ("annual", "both"):
        phase = 2*np.pi*(cal.dayofyear.to_numpy()-1)/np.where(cal.is_leap_year,366,365)
        columns.update(day_sin=np.sin(phase), day_cos=np.cos(phase))
    return np.column_stack(list(columns.values())).astype("float32"), list(columns)


LEGACY = "f0a12b0f2ac768c1c6d40f4489cf1fa1673934af34fee0003ad6956dbcd28b5d"


def complete(run, cfg):
    if not run.exists():
        return False
    path = run/"config.json"
    if not path.exists():
        if (run/"results.json").exists():
            raise ValueError(f"Missing configuration in {run}")
        return False
    old = json.loads(path.read_text())
    # Only the original Windows pilot may differ in runtime and runner hash.
    if old["code"]["pilot_climate.py"] == LEGACY:
        for key in ("torch","numpy","pandas","platform"):
            old[key] = cfg[key]
        old["code"]["pilot_climate.py"] = cfg["code"]["pilot_climate.py"]
    if old != cfg:
        raise ValueError(f"Configuration mismatch in {run}")
    if not (run/"results.json").exists():
        return False
    result = json.loads((run/"results.json").read_text())
    if not result["validation"]["windows"] or not all(
            (run/f).is_file() and (run/f).stat().st_size for f in ("validation.csv","best.pth")):
        raise ValueError(f"Incomplete saved results in {run}")
    return True


def fit(run, cfg, data, inputs):
    if run.exists():
        backup = run.parent/"interrupted"/(run.name+datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
        backup.parent.mkdir(parents=True,exist_ok=True)
        run.rename(backup)
        print("Archived unfinished run",backup)
    run.mkdir(parents=True)
    (run/"config.json").write_text(json.dumps(cfg,indent=2))
    cal, raw, scaled, base, rows, mean, std = data
    w = cfg["history"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = [t for t in rows["train"] if t>=w]
    starts = np.asarray(rows["val"])
    x,y = windows(inputs, scaled, train, w, 3)
    vx,vy = windows(inputs, scaled, starts, w, 3)
    batches = DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),128,shuffle=True)
    model = LSTM(inputs.shape[1],64,3)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    best, epoch = float("inf"), 0

    def predict():
        model.eval()
        with torch.no_grad():
            return torch.cat([model(batch) for batch in torch.from_numpy(vx).split(128)]).numpy()

    for ep in range(1,cfg["epochs"]+1):
        model.train()
        for xb,yb in batches:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xb),yb)
            loss.backward()
            opt.step()
        rmse = scores(predict(),vy,std)["temperature_rmse"]
        if not np.isfinite(rmse):
            raise ValueError("Nonfinite validation error")
        print(run, ep, rmse, flush=True)
        if rmse < best:
            best, epoch = rmse, ep
            torch.save(model.state_dict(),run/"best.pth")
        if ep-epoch >= 8:
            break
    opts = {"weights_only":True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    model.load_state_dict(torch.load(run/"best.pth",map_location="cpu",**opts))
    pred = predict()
    lead = np.tile([1,2,3],len(starts))
    origin = np.repeat(starts-1,3)
    table = pd.DataFrame(dict(origin_bin=cal[origin], target_bin=cal[origin+lead], lead=lead,
                              observed_c=raw[origin+lead,0], predicted_c=pred[:,:,0].ravel()*std[0]+mean[0]))
    metrics = scores(pred,vy,std)
    assert np.isclose((table.predicted_c-table.observed_c).abs().mean(),metrics["temperature_mae"],atol=1e-5)
    table.to_csv(run/"validation.csv",index=False)
    result = dict(best_epoch=epoch, train_windows=len(train), validation=metrics)
    tmp = run/"results.tmp"
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(run/"results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plan-only",action="store_true",help="Verify data and count remaining fits without training")
    args = parser.parse_args()
    if not args.plan_only and sys.platform != "linux":
        parser.error("Training requires Linux. Run from the server project directory.")
    done = pending = 0
    torch.set_num_threads(4)
    root = ROOT/("pilot" if args.full else "smoke")/f"seed_{args.seed}"
    if not args.plan_only: root.mkdir(parents=True, exist_ok=True)
    plan = list(itertools.product(["OMDB","BIKF","WSSS"], WIDTHS, MODES))
    assert len(set(plan)) == 144
    if not args.plan_only: pd.DataFrame(plan, columns=["station","history","mode"]).to_csv(root/"pilot_plan.csv",index=False)
    sources = pd.read_csv(ROOT/"sources.csv")
    code = {f:digest(Path(f)) for f in ("pilot_climate.py","climate_zone_train.py","baseline_models.py")}
    for site, jobs in itertools.groupby(plan if args.full else [("OMDB",7,"both")],key=lambda x:x[0]):
        hashes = {p.name:digest(p) for p in sorted(DATA.glob(site+"_*.csv"))}
        expected = {Path(row.file.replace(chr(92),"/")).name:row.sha256 for row in sources.itertuples() if row.station==site}
        if hashes != expected:
            raise ValueError("Data changed. Repeat audit in a fresh version.")
        data = load_station(DATA,site,1,3,False)
        cal, raw, scaled, base, rows, mean, std = data
        modes = {m:features(cal,base,m) for m in MODES}
        assert [v[0].shape[1] for v in modes.values()] == [2,4,4,6]
        assert np.array_equal(modes["both"][0][:,2:4], modes["daily"][0][:,2:])
        assert np.array_equal(modes["both"][0][:,4:], modes["annual"][0][:,2:])
        for _,w,mode in jobs:
            inputs, names = modes[mode]
            cfg = dict(station=site, history=w, mode=mode, seed=args.seed, model="lstm",
                       epochs=50 if args.full else 1, hidden=64, patience=8, batch_size=128,
                       threads=4, residual=False, out_steps=3, features=names, mean=mean.tolist(),
                       std=std.tolist(), calendar="source hour bin, annual 365/366", data=hashes,
                       code=code, torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__)
            cfg["platform"] = sys.platform
            run = root/site/f"in{w}_{mode}"
            if complete(run,cfg):
                done += 1
                print("Skip",run)
                continue
            pending += 1
            print("Pending" if args.plan_only else "Training",run,flush=True)
            if not args.plan_only:
                fit(run,cfg,data,inputs)
    print("Previously completed:",done,"Pending:" if args.plan_only else "Newly trained:",pending)


if __name__ == "__main__":
    main()

