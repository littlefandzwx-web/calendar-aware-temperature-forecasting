"""Verify the 144 pilot exports and compare paired validation errors."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd

ROOT = Path("research_results/v1/pilot/seed_42")
MODES = ["none","daily","annual","both"]
WIDTHS = [1,2,3,4,6,7,9,12,18,24,36,48]


def main():
    records, effects, missing = [], [], []
    for site in ["OMDB","BIKF","WSSS"]:
        reference = None
        errors = {}
        for w,mode in itertools.product(WIDTHS,MODES):
            run = ROOT/site/f"in{w}_{mode}"
            if not (run/"results.json").is_file():
                missing.append((site,w,mode))
                continue
            cfg = json.loads((run/"config.json").read_text())
            if (cfg["station"],cfg["history"],cfg["mode"],cfg["seed"],cfg["model"],cfg["residual"]) != (site,w,mode,42,"lstm",False):
                raise ValueError(f"Incorrect configuration {run}")
            d = pd.read_csv(run/"validation.csv",parse_dates=["origin_bin","target_bin"])
            d = d.sort_values(["origin_bin","lead"]).reset_index(drop=True)
            key = d[["origin_bin","target_bin","lead","observed_c"]]
            if reference is None:
                reference = key
            if not key.equals(reference) or d.duplicated(["origin_bin","lead"]).any():
                raise ValueError(f"Unmatched validation rows {run}")
            metrics = json.loads((run/"results.json").read_text())["validation"]
            if not np.array_equal(d.lead,np.tile([1,2,3],metrics["windows"])) or not (
                    d.target_bin-d.origin_bin == pd.to_timedelta(d.lead,unit="h")).all():
                raise ValueError(f"Lead mismatch {run}")
            err = np.abs(d.predicted_c.to_numpy()-d.observed_c.to_numpy()).reshape(-1,3)
            if not np.isclose(err.mean(),metrics["temperature_mae"],atol=1e-5):
                raise ValueError(f"MAE mismatch {run}")
            errors[w,mode] = [err.mean(),*err.mean(axis=0)]
            records.append([site,w,mode,len(err),*errors[w,mode]])
        if all((w,m) in errors for w in (7,24) for m in MODES):
            for i,lead in enumerate(["overall","1","2","3"]):
                penalties = [errors[7,m][i]-errors[24,m][i] for m in MODES]
                effects.append([site,lead,*penalties,penalties[0]-penalties[-1]])
    print(len(records),"of 144 validation exports verified")
    if missing:
        raise SystemExit(f"{len(missing)} incomplete. First missing: {missing[0]}. Wait for the pilot.")
    summary = pd.DataFrame(records,columns=["station","history","mode","origins","mae","mae1","mae2","mae3"])
    paired = pd.DataFrame(effects,columns=["station","lead",*["penalty_"+m for m in MODES],"effect_c"])
    summary.to_csv(ROOT/"validation_summary.csv",index=False)
    paired.to_csv(ROOT/"validation_effects.csv",index=False)
    print(paired.to_string(index=False))
    print("Positive effect_c means calendar features reduced the 7 h versus 24 h penalty.")


if __name__ == "__main__":
    main()
