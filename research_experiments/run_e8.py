"""E8 local direct LSTM fits. Plan B reuses Plan A. Default is read-only."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import main_climate as e3

DATA = Path('data/e8_ghcnh')
OUT = Path('research_results/e8_ghcnh/v1')
SEEDS = {'A': (42,), 'B': (42, 123, 2024)}
CORE = {'AEI0000OMDB','BLI0000SLLP','USW00023174','USW00013874','ICW00016201','UKI0000EGLL','SNI0000WSSS'}


def panel():
    path = DATA/'stations.csv'
    if not path.is_file():
        raise SystemExit("No frozen panel yet. Finish E8 data preparation first.")
    df = e3.pd.read_csv(path,keep_default_na=False)
    if len(df)!=100 or df.station.nunique()!=100 or CORE.intersection(df.station):
        raise ValueError("Invalid E8 station roster")
    if df[['min_year','train','val','test']].min().min()<.90:
        raise ValueError("Coverage below E8 threshold")
    for row in df.itertuples():
        files = list((DATA/'hourly').glob(row.station+'_*.csv'))
        if len(files)!=1 or e3.digest(files[0])!=row.sha256:
            raise ValueError("Unexpected input: "+row.station)
    return dict(zip(df.station,df.sha256))


def jobs(stations,plan):
    return list(itertools.product(SEEDS[plan],stations,(7,24),('none','both')))


def folder(seed,site,w,mode):
    return OUT/site/'lstm'/f'seed_{seed}'/f'in{w}_{mode}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',choices=SEEDS,default='A')
    parser.add_argument('--stations',nargs='+',help='Optional subset of GHCNh identifiers')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--train',action='store_true')
    group.add_argument('--test',action='store_true',help='Held-out inference only after protocol freeze')
    group.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if (args.train or args.test) and sys.platform!='linux':
        parser.error('Run model jobs on the Linux server.')
    roster=panel()
    selected=list(roster) if not args.stations else list(dict.fromkeys(args.stations))
    if not set(selected).issubset(roster):
        parser.error('Station outside the frozen E8 panel')
    tasks=jobs(selected,args.plan)
    done=sum((folder(*job)/'val.json').is_file() for job in tasks)
    print(f'Plan {args.plan}: {len(tasks)} configurations, {done} validation result files',flush=True)
    if args.status:
        return
    e3.torch.set_num_threads(4)
    paths=[Path(__file__),e3.HERE/'main_climate.py',e3.HERE/'pilot_climate.py',
           e3.HERE/'audit_climate.py',Path('climate_zone_train.py'),Path('baseline_models.py')]
    code={p.name:e3.digest(p) for p in paths}
    roster_hash=e3.digest(DATA/'stations.csv')
    last=None
    checked=set()
    for i,(seed,site,w,mode) in enumerate(tasks,1):
        if not args.train and not args.test and site in checked:
            continue
        if last!=site:
            cal,raw,scaled,base,rows,mean,std=e3.load_station(DATA/'hourly',site,7,3,False)
            if len(cal)!=52608 or not all(len(v)>0 for v in rows.values()):
                raise ValueError(site+' unexpected coverage')
            modes={name:e3.features(cal,base,name) for name in ('none','both')}
            if not all(e3.np.isfinite(x).all() for x,_ in modes.values()):
                raise ValueError(site+' nonfinite input')
            print(site,'validation origins',len(rows['val']),flush=True)
            last=site
            checked.add(site)
        if not args.train and not args.test:
            continue
        inputs,names=modes[mode]
        valid={k:[t for t in v if t>=w] for k,v in rows.items()}
        cfg=dict(station=site,source='GHCNh 2020-2025',model='lstm',history=w,mode=mode,
                 features=names,seed=seed,hidden=64,residual=False,out_steps=3,epochs=50,
                 patience=8,batch_size=128,threads=4,learning_rate=.001,mean=mean.tolist(),
                 std=std.tolist(),calendar='UTC hour bins, annual 365/366',data=roster[site],
                 roster_sha256=roster_hash,code=code,torch=str(e3.torch.__version__),
                 numpy=e3.np.__version__,pandas=e3.pd.__version__)
        run=folder(seed,site,w,mode)
        print(f'[{i}/{len(tasks)}]',run,flush=True)
        e3.run_one(run,cfg,(cal,raw,scaled,base,valid,mean,std),inputs,args.test)
    if not args.train and not args.test:
        print('Input checks complete. No training performed.')


if __name__=='__main__':
    main()
