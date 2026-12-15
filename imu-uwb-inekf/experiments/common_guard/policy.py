"""Cross-source safety calibration. The action itself never sees test errors."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'evidence'
RHO = .2
ARMS = ('GG','EE')
MODES = ('shared','zero','split','line')


def load():
    with np.load(OUT/'errors.npz') as a:
        return pd.read_csv(OUT/'windows.csv'),dict(a)


def norm(x):
    return np.sqrt((x*x).sum(-1))


def unit_direction(v):
    d = norm(v)
    return d,v/np.maximum(1.e-12,d[:,None])


def critical(v,h,rel,strict=False):
    d,u = unit_direction(v)
    along = np.einsum('ijk,ik->ij',rel,u).min(1)
    allowance = np.where(h>RHO,np.maximum(0.,along),0.)
    if strict:
        # Demand directional clearance >= remaining radius + action.
        return np.where(d>RHO,np.maximum(0.,d-along),0.)
    return np.maximum(0.,d-RHO-allowance)


def train(meta,valid,required,alpha=.05):
    # One independent score per unit if units are exchangeable. Never train on the test source.
    obs = meta.loc[valid,['source','unit']].copy()
    obs['peak'] = required[valid]
    peaks = obs.groupby(['source','unit']).peak.max().reset_index()
    values = np.zeros(len(meta))
    out = []
    for source in meta.source.unique():
        scores = peaks[peaks.source!=source].peak.to_numpy()
        k = int(np.ceil((1.-alpha)*(len(scores)+1)))
        q = np.sort(scores)[k-1] if k<=len(scores) else np.inf
        values[meta.source.to_numpy()==source] = q
        out.append(dict(source=source,ntrain=len(scores),rank=k,q=q))
    return values,pd.DataFrame(out)


def translate(v,guard):
    d,u = unit_direction(v)
    return np.maximum(0.,d-RHO-guard)[:,None]*u


def plans(meta,data,arm):
    h = data[arm+'_h'][:,0]
    rel = data[arm+'_rel'][:,0]
    valid = data['valid'][:,0]
    j = ARMS.index(arm)
    full = data['full'][:,j]
    cloud = data['delete'][:,j]
    orig = data[arm+'_orig']
    accept = data[arm+'_gate']>np.log(1200.)
    yield 'baseline',np.zeros_like(orig),None
    yield 'prior',orig*accept[:,None],None
    for name,v in [('shared',cloud[:,0]),('zero',cloud[:,1]),('split',cloud[:,2]),
                   ('line',cloud[:,3]),('single',full[:,0])]:
        yield name+'_raw',translate(v,0.),None
        need = critical(v,h,rel)
        bound,table = train(meta,valid,need)
        yield name,translate(v,bound),table
        if name=='shared':
            yield 'whole',v*(norm(v)>RHO+bound)[:,None],None
            yield 'whole_raw',v*(norm(v)>RHO)[:,None],None
            alt,t = train(meta,valid,need,.1)
            yield 'ten',translate(v,alt),t
            strict,t = train(meta,valid,critical(v,h,rel,True))
            yield 'strict',translate(v,strict),t
            yield 'prediction',translate(v,0.)*accept[:,None],None
            yield 'combined',translate(v,bound)*accept[:,None],None
