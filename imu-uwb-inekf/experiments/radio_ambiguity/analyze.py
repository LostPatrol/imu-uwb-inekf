"""Score finite-bank limits, state selection and next-interval prediction separately."""
from pathlib import Path
import numpy as np
import pandas as pd
from geometry import balls,threshold,ambiguity,curve

OUT = Path(__file__).resolve().parent/'evidence'
MODES = ['raw','offset','slope']
IDS = ['source','site','unit','name','arm','t','H','direction']
GROUP = ['arm','direction','H','model','source']


def data(stem='panel'):
    keys = pd.read_csv(OUT/(stem+'.csv.gz'))
    with np.load(OUT/(stem+'.npz')) as storage:
        return keys,{k:storage[k] for k in storage.files}


def derive(keys,pack):
    k = pack['sep'].shape[1]
    m = k*(k-1)//2
    target = balls(pack['sep'])
    frames = []
    row = np.arange(len(keys))
    for i,model in enumerate(MODES):
        radio = balls(pack['D'][:,i])
        gain,ratio = curve(target,radio,m)
        frame = keys.copy()
        frame['model'] = model
        frame['spread'] = target.max(axis=1)
        frame['gain'] = gain
        frame['ratio'] = ratio
        frame['target_miss'] = pack['target_error'].min(axis=1)
        frame['target_allbad'] = frame.target_miss>.2
        frame['allbad'] = frame.miss>.2
        frame['failure'] = frame.best_xy>.2
        frame['absent_fail'] = frame.failure&frame.allbad
        for cm in (10,20,40):
            limit = threshold(target,radio,.01*cm)
            pair = threshold(target[:,:m],radio[:,:m],.01*cm)
            # Monotone risk, zero if the threshold can never be breached.
            frame[f'risk{cm}'] = 1./(1.+limit)
            frame[f'pair{cm}'] = 1./(1.+pair)
            frame[f'conflict{cm}'] = np.isfinite(limit)
            frame[f'triple{cm}'] = limit<pair-1.e-8
        for noise in (1,2,4,8):
            frame[f'r{noise}'] = ambiguity(target,radio,noise)
        score = pack['cost'][:,i]
        dof = pack['dof'][:,i]
        pick = score.argmin(axis=1)
        frame['dof'] = dof
        frame['fit'] = score.min(axis=1)/np.sqrt(np.maximum(1,dof))
        frame['current_fit'] = score[row,keys.win]/np.sqrt(np.maximum(1,dof))
        frame['pick'] = pick
        frame['xy'] = pack['xy'][row,pick]
        frame['yaw'] = pack['yaw'][row,pick]
        frame['pick_next'] = pack['next'][row,pick]
        frame['ok'] = ((frame.xy<=.2)&(frame.yaw<=15)).astype(float)
        frame['different'] = pick!=keys.win
        frame['fit_miss'] = pack['target_error'][row,pick]
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


SIGNALS = ['risk10','risk20','risk40','pair20','r1','r2','r4','r8','spread','fit','current_fit','cov','innov']


def stratified(df,signals=SIGNALS):
    """Midrank Spearman by source and readout. Average devices within session first."""
    groups = GROUP+['t']
    units = df.groupby(groups+['unit'],sort=False)[signals+['next_rmse']].mean().reset_index()
    # Rank across independent recording units at identical times; exact ties use midranks.
    ranks = units.groupby(groups,sort=False)[signals+['next_rmse']].rank()
    idx = [units[c] for c in groups]
    z = ranks-ranks.groupby(idx,sort=False).transform('mean')
    z /= np.sqrt((z*z).groupby(idx,sort=False).transform('sum')).replace(0,np.nan)
    vals = z[signals].mul(z.next_rmse,axis=0).groupby(idx,sort=False).sum(min_count=1)
    layers = vals.reset_index().melt(id_vars=groups,var_name='signal',value_name='rho')
    agg = layers.groupby(GROUP+['signal']).rho.agg(['mean','count','size']).reset_index()
    return agg,layers


def driver(df):
    x = df[df.valid==1].copy()
    x['any_xy'] = 1.-x.allbad
    x['err2'] = x.xy**2
    x['best2'] = x.best_xy**2
    x['avg2'] = x.avg_xy**2
    x['oracle2'] = x.miss**2
    x['risky'] = x.gain>1.e-6
    x['mm'] = x.gain>.001
    fields = ['conflict10','conflict20','conflict40','triple10','triple20','triple40','risky','mm',
              'ok','best_ok','any_ok','avg_ok','allbad','target_allbad','failure','absent_fail',
              'different','gain','spread','pick_next','next_rmse','oracle_next']
    rec = x.groupby(GROUP+['unit','name'])[fields+['err2','best2','avg2','oracle2']].mean().reset_index()
    for c in ['err2','best2','avg2','oracle2']:
        rec[c] = np.sqrt(rec[c])
    rec = rec.rename(columns={'err2':'pick_rmse','best2':'win_rmse','avg2':'avg_rmse','oracle2':'oracle_rmse'})
    unit = rec.drop(columns='name').groupby(GROUP+['unit']).mean().reset_index()
    mean = unit.drop(columns='unit').groupby(GROUP).mean().reset_index()
    mean['missing_share'] = mean.absent_fail/mean.failure
    return mean,unit


def write(stem='panel'):
    keys,arrays = data(stem)
    df = derive(keys,arrays)
    tables = {}
    tables['summary'],tables['units'] = driver(df)
    tables['rank'],tables['strata'] = stratified(df)
    tables['support'] = df.groupby(GROUP).agg(
        n=('name','size'),valid=('valid','sum'),units=('unit','nunique'),future_min=('future_n','min'),
        dof=('dof','min'),conflict=('conflict20','sum'),triple=('triple20','sum'),
        gain_1mm=('gain',lambda s:(s>.001).sum()),max_gain=('gain','max'),max_ratio=('ratio','max')).reset_index()
    tables['readout'] = df[(df.H==2)&(df.model=='offset')]
    for key,values in tables.items():
        prefix = '' if stem=='panel' else stem+'_'
        values.to_csv(OUT/(prefix+key+'.csv'),index=False,float_format='%.11g')
    main = "arm=='GG' and H==2 and model=='offset'"
    print(tables['summary'].query(main)[['source','direction','conflict20','allbad','missing_share',
                                       'ok','best_ok','avg_ok','pick_rmse','win_rmse']].round(3).to_string(index=False))
    print(tables['rank'].query(main).pivot(index=['source','direction'],columns='signal',values='mean')
          [['risk20','r2','spread','fit','cov','innov']].round(3).to_string())
    print('valid',df.valid.mean(),'max',df.ratio.max(),df.gain.max(),'min df',df.dof.min())


if __name__=='__main__':
    write()
