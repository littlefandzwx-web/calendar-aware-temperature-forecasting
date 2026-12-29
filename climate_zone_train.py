"""Train one climate-zone station model from station/year CSVs."""
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from baseline_models import LSTM, TCN
from experiment_model import ForecastModel


def load_station(root, station, history, horizon, use_time):
    files = sorted(Path(root).glob(station + '_*.csv'))
    if not files: raise FileNotFoundError('No CSV files for station ' + station)
    frames = [pd.read_csv(f, usecols=['station','valid','temp_c','relh']) for f in files]
    df = pd.concat(frames, ignore_index=True)
    # Some filenames use ICAO codes while the CSV uses the local code
    # (for example KLAX files contain station=LAX). Accept both forms.
    station_values = df['station'].astype(str).str.strip()
    accepted = {station}
    if len(station) == 4 and station.startswith('K'):
        accepted.add(station[1:])
    df = df[station_values.isin(accepted)].copy()
    if df.empty:
        raise ValueError('No rows for station {} in {}'.format(station, files[0]))
    df['valid'] = pd.to_datetime(df.valid, errors='coerce')
    # Observations may be recorded at :50 (for example 00:50); align them to the hour.
    df['valid'] = df['valid'].dt.floor('h')
    df = df.dropna(subset=['valid']).drop_duplicates('valid', keep='last').set_index('valid').sort_index()
    if df.empty:
        raise ValueError('No valid timestamps for station {}'.format(station))
    df = df[['temp_c','relh']].apply(pd.to_numeric, errors='coerce')
    df.loc[~df.temp_c.between(-90, 60), 'temp_c'] = np.nan
    df.loc[~df.relh.between(0, 100), 'relh'] = np.nan
    calendar = pd.date_range(df.index.min().floor('h'), df.index.max().floor('h'), freq='h')
    raw = df.reindex(calendar).to_numpy(np.float32); n=len(raw); tr=int(n*.7); va=int(n*.9)
    mean=np.nanmean(raw[:tr],axis=0); std=np.maximum(np.nanstd(raw[:tr],axis=0),1e-6)
    scaled=((raw-mean)/std).astype(np.float32)
    filled=pd.DataFrame(scaled).ffill(limit=6).fillna(0).to_numpy(np.float32)
    if use_time:
        hour=2*np.pi*calendar.hour.to_numpy()/24.; day=2*np.pi*(calendar.dayofyear.to_numpy()-1)/365.25
        clock=np.stack([np.sin(hour),np.cos(hour),np.sin(day),np.cos(day)],axis=1).astype(np.float32)
        inputs=np.concatenate([filled,clock],axis=1)
    else: inputs=filled
    rows={'train':[],'val':[],'test':[]}
    for t in range(history,n-horizon+1):
        end=t+horizon
        if t<tr<end or t<va<end or not np.isfinite(scaled[t:end]).all(): continue
        key='train' if end<=tr else ('val' if end<=va else 'test'); rows[key].append(t)
    return calendar, raw, scaled, inputs, rows, mean, std


def windows(inputs, scaled, starts, history, horizon):
    x=np.stack([inputs[t-history:t] for t in starts]).astype(np.float32)
    y=np.stack([scaled[t:t+horizon] for t in starts]).astype(np.float32)
    return x,y


def scores(pred,true,std):
    e=(pred-true)*std
    result={'temperature_mae':float(np.abs(e[:,:,0]).mean()),'temperature_rmse':float(np.sqrt(np.square(e[:,:,0]).mean())),
            'humidity_mae':float(np.abs(e[:,:,1]).mean()),'humidity_rmse':float(np.sqrt(np.square(e[:,:,1]).mean())),
            'windows':int(len(e)),'per_horizon':{}}
    for h in range(e.shape[1]):
        result['per_horizon'][str(h+1)]={'temperature_mae':float(np.abs(e[:,h,0]).mean()),
            'temperature_rmse':float(np.sqrt(np.square(e[:,h,0]).mean())),
            'humidity_mae':float(np.abs(e[:,h,1]).mean()),'humidity_rmse':float(np.sqrt(np.square(e[:,h,1]).mean()))}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--station',required=True);p.add_argument('--model',choices=['xgboost','lstm','tcn','kansformer'],required=True)
    p.add_argument('--in-steps',type=int,default=24);p.add_argument('--out-steps',type=int,default=3);p.add_argument('--use-time',choices=['yes','no'],default='no');p.add_argument('--residual',action='store_true')
    p.add_argument('--data-dir',type=Path,default=Path('data/climate_zone'));p.add_argument('--output',type=Path,default=Path('climate_zone_runs'))
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=8);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--hidden',type=int,default=32);p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.in_steps<1 or a.out_steps<1:p.error('window sizes must be positive')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(a.threads)
    cal,raw,scaled,inputs,rows,mean,std=load_station(a.data_dir,a.station,a.in_steps,a.out_steps,a.use_time=='yes')
    xtr,ytr=windows(inputs,scaled,rows['train'],a.in_steps,a.out_steps);xv,yv=windows(inputs,scaled,rows['val'],a.in_steps,a.out_steps);xt,yt=windows(inputs,scaled,rows['test'],a.in_steps,a.out_steps)
    if a.residual:
        ytr=ytr-xtr[:,-1,:2][:,None,:]
        yv_fit=yv-xv[:,-1,:2][:,None,:]
    else: yv_fit=yv
    run=a.output/a.station/'{}_in{}_out{}_time{}_residual{}'.format(a.model,a.in_steps,a.out_steps,a.use_time,'yes' if a.residual else 'no');run.mkdir(parents=True,exist_ok=True)
    feature_names=['TEM_scaled','RHU_scaled']+(['hour_sin','hour_cos','day_sin','day_cos'] if a.use_time=='yes' else [])
    config={'station':a.station,'model':a.model,'in_steps':a.in_steps,'out_steps':a.out_steps,'use_time':a.use_time,'residual':a.residual,'mean':mean.tolist(),'std':std.tolist(),'features':feature_names,'hidden':a.hidden,'calendar_start':str(cal[0])}
    (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if a.model=='xgboost':
        from xgboost import XGBRegressor
        models=[]
        for j in range(a.out_steps*2):
            m=XGBRegressor(n_estimators=100,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.5,n_jobs=a.threads,random_state=a.seed,objective='reg:squarederror')
            m.fit(xtr.reshape(len(xtr),-1),ytr[:,j//2,j%2],eval_set=[(xv.reshape(len(xv),-1),yv_fit[:,j//2,j%2])],verbose=False);models.append(m)
        pred=np.stack([m.predict(xt.reshape(len(xt),-1)) for m in models],axis=1).reshape(len(xt),a.out_steps,2)
        if a.residual:pred+=xt[:,-1,:2][:,None,:]
        import joblib;joblib.dump(models,run/'models.joblib')
    else:
        model=(ForecastModel('kansformer',inputs.shape[1],a.in_steps,a.out_steps,hidden=a.hidden,target_indices=[0,1],residual=False) if a.model=='kansformer' else (LSTM(inputs.shape[1],a.hidden,a.out_steps) if a.model=='lstm' else TCN(inputs.shape[1],a.hidden,a.out_steps))).to('cpu')
        tr=DataLoader(TensorDataset(torch.from_numpy(xtr),torch.from_numpy(ytr)),a.batch_size,shuffle=True);va=DataLoader(TensorDataset(torch.from_numpy(xv),torch.from_numpy(yv_fit)),a.batch_size);opt=torch.optim.Adam(model.parameters(),lr=1e-3);best=float('inf');stale=0
        for ep in range(1,a.epochs+1):
            model.train()
            for x,y in tr:opt.zero_grad();loss=torch.nn.functional.mse_loss(model(x),y);loss.backward();opt.step()
            model.eval();pp=[]
            with torch.no_grad():
                for x,_ in va:pp.append(model(x).numpy())
            pval=np.concatenate(pp)+(xv[:,-1,:2][:,None,:] if a.residual else 0);score=scores(pval,yv,std)['temperature_rmse'];print(a.model,ep,score,flush=True)
            if score<best:best=score;stale=0;torch.save(model.state_dict(),run/'best.pth')
            else:stale+=1
            if stale>=a.patience:break
        model.load_state_dict(torch.load(run/'best.pth',map_location='cpu'));model.eval()
        with torch.no_grad():
            pred=np.concatenate([model(torch.from_numpy(xt[i:i+a.batch_size])).numpy() for i in range(0,len(xt),a.batch_size)])
        if a.residual:pred+=xt[:,-1,:2][:,None,:]
    result={'config':config,'test':scores(pred,yt,std)};(run/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print('Saved:',run)

if __name__=='__main__':main()
