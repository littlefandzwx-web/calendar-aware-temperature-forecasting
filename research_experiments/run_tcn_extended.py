"""E3b. Default checks inputs only. Use --train on the Linux server."""
import argparse
import sys
from pathlib import Path

import main_climate as e3
from tcn_extended import TCNExtended
from verify_receptive_field import verify

NAME = "tcn_extended"


def build(name, channels, width):
    if name != NAME or width > TCNExtended.receptive_field:
        raise ValueError((name, width))
    return TCNExtended(channels, hidden=64, horizon=3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["iem", "ghcnh"], required=True)
    p.add_argument("--stations", nargs="+", choices=e3.SITES, default=e3.SITES)
    p.add_argument("--seeds", type=int, nargs="+", choices=e3.SEEDS, default=e3.SEEDS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = p.parse_args()
    if (args.train or args.test) and sys.platform != "linux":
        p.error("Training and evaluation require the Linux server.")
    root, data = e3.ROOT, e3.DATA
    if args.source == "ghcnh":
        root = Path("research_results/ghcnh_2020_2025/v1")
        data = root / "hourly"
    jobs = [(s, seed, w, m) for s, model, seed, w, m in e3.plan("main")
            if model == "tcn" and s in args.stations and seed in args.seeds]
    print(args.source, len(jobs), "configurations under", root / "e3b")
    e3.torch.set_num_threads(4)
    verify()
    sources = e3.pd.read_csv(root / "sources.csv")
    files = [e3.HERE / name for name in ("run_tcn_extended.py", "tcn_extended.py",
             "main_climate.py", "pilot_climate.py", "audit_climate.py")]
    files.extend([Path("climate_zone_train.py"), Path("baseline_models.py")])
    code = {f.name: e3.digest(f) for f in files}
    previous = None
    for i, (site, seed, w, m) in enumerate(jobs, 1):
        if site != previous:
            hashes = {f.name: e3.digest(f) for f in sorted(data.glob(site + "_*.csv"))}
            expected = {Path(r.file.replace(chr(92), "/")).name: r.sha256
                        for r in sources.itertuples() if r.station == site}
            if not hashes or hashes != expected:
                raise ValueError("Source mismatch for " + site)
            cal, raw, scaled, base, rows, mean, std = e3.load_station(data, site, 7, 3, False)
            modes = {a: e3.features(cal, base, a) for a in ("none", "both")}
            print(site, len(rows["val"]), "validation origins", flush=True)
            previous = site
        inputs, names = modes[m]
        filtered = {k: [t for t in v if t >= w] for k,v in rows.items()}
        if not filtered["train"] or not filtered["val"] or inputs.shape[1] != (2 if m=="none" else 6):
            raise ValueError((site, w, m))
        if not (args.train or args.test):
            continue
        cfg = dict(station=site, model=NAME, source=args.source, seed=seed, history=w,
                   mode=m, features=names, out_steps=3, residual=False, hidden=64,
                   dilations=list(TCNExtended.dilations), padding="causal", kernel_size=3,
                   receptive_field=TCNExtended.receptive_field, epochs=50, patience=8,
                   batch_size=128, threads=4, learning_rate=.001, mean=mean.tolist(),
                   std=std.tolist(), calendar="source hour bin, annual 365/366",
                   data=hashes, code=code, torch=str(e3.torch.__version__),
                   numpy=e3.np.__version__, pandas=e3.pd.__version__)
        run = root/"e3b"/site/NAME/f"seed_{seed}"/f"in{w}_{m}"
        print(f"[{i}/{len(jobs)}]",run,flush=True)
        # Use E3's existing training and export logic without changing its hashed files.
        original = e3.build
        try:
            e3.build = build
            e3.run_one(run,cfg,(cal,raw,scaled,base,filtered,mean,std),inputs,args.test)
        finally:
            e3.build = original
    if not (args.train or args.test):
        print("Preflight passed. No training.")


if __name__ == "__main__":
    main()

