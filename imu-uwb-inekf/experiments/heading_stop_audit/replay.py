"""Audit-only. Read cached independent tracks. Never update a filter or learn a decision rule."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
E = HERE/'evidence'
E.mkdir(exist_ok=True)
SCOPE = HERE.parent/'heading_scope'
UNIFIED = HERE.parent/'heading_unified'
sys.path.insert(0,str(SCOPE))
from scope import combine, cases, lock
from signals import heading, wrap, outcome

HZ = 20
DURATION = 30.
LIMIT = 20.
START = 5.
HOLD = 41
YAW = np.radians(15.)
DIST = .20


def triggers(q):
    """Only times, scores and predicted states/variances enter the retrospective first crossings."""
    t = q[0,:,0]
    w = softmax(-q[:,:,19],axis=0)
    lead = w.argmax(0)
    neff = 1./(w*w).sum(0)
    sd = np.full(len(t),np.nan)
    masks = {f'Commit{i}': t>=i for i in [5,10,20]}
    for pct in (95,99):
        masks[f'W{pct}'] = w.max(0)>=pct/100
        hit = sliding_window_view(w,HZ+1,axis=1).min(-1).max(0)>=pct/100
        masks[f'P{pct}'] = np.r_[np.zeros(HZ,dtype=bool),hit]
    masks['ESS'] = neff<2.
    if q.shape[-1]==21:
        psi = heading(q)
        mean = (np.exp(1j*psi)*w).sum(0)
        assert q[:,:,20].min()>=-1e-10
        var = ((q[:,:,20]+wrap(psi-np.angle(mean))**2)*w).sum(0)
        sd = np.sqrt(np.maximum(0,var))
        masks['SD'] = (sd<.262)&(abs(mean)>1.e-12)
    for policy,mask in masks.items():
        hits = np.flatnonzero((t>=START)&mask)
        if len(hits):
            j = hits[0]
            k = lead[j]
            yield policy,j,dict(winner=int(k),peak=w[k,j],ess=neff[j],sd_deg=np.degrees(sd[j]),
                                changed=int(k!=lead[-1]))
        else:
            yield policy,None,{}


def score(q,truth,meta,reference,old=None):
    """Post-decision scoring. The full bank at the identical time is the counterfactual."""
    decisions = list(triggers(q))
    t = q[0,:,0]
    assert np.all(q[:,:,0]==t)
    np.testing.assert_allclose(np.diff(t),1/HZ,atol=1e-8)
    gt = truth[-len(t):]
    np.testing.assert_allclose(t,gt[:,0],atol=1e-8)
    assert np.isfinite(q).all()
    valid = np.isfinite(gt).all(1)
    data = np.concatenate([q,combine(q,'soft')[None,:,:]])
    y = np.abs(wrap(heading(data)-gt[:,3]))
    d = np.linalg.norm(data[:,:,1:3]-gt[:,1:3],axis=2)
    ok = (y<=YAW)&(d<=DIST)&valid
    # Supplemental diagnosis. Continuing to select the best live track separates
    # the cost of discarding alternatives from the effect of averaging attitudes.
    lead = q[:,:,19].argmin(0)
    idx = np.arange(len(t))
    active = ok[lead,idx]
    active_yaw = y[lead,idx]
    start = np.searchsorted(t,START)
    assert len(t)-start==500
    # Hindsight timing diagnostic only. Are any later release times feasible
    # for the branch leading at the given time? No future label reaches triggers().
    ix = np.flatnonzero((t>=START)&(t<=LIMIT+1e-9))
    complete = sliding_window_view(valid,HOLD)[ix].all(1)
    def attainable(err,bound):
        below = sliding_window_view(err[:4]**2,HOLD,axis=1)[:,ix].mean(-1)<=bound**2
        return below & (err[:4,ix]<=bound) & complete
    yo_all = attainable(y,YAW)
    both_all = yo_all & attainable(d,DIST)
    def first_valid(a):
        matches = np.flatnonzero(a)
        return t[ix[matches[0]]] if len(matches) else np.nan
    def by_leader(a):
        return a[lead[ix],np.arange(len(ix))]
    timing = dict(first_lead=first_valid(by_leader(both_all)),first_any=first_valid(both_all.any(0)),
                  first_yaw=first_valid(by_leader(yo_all)),complete_ticks=int(complete.sum()))
    base = ok[-1,start:].mean()
    np.testing.assert_allclose(base,reference,atol=1e-8)
    rows = []
    for method,j,info in decisions:
        def net(index):
            if index is None:
                return 0.
            k = info['winner']
            return (ok[k,index:].sum()-ok[-1,index:].sum())/500.
        if old is not None and method in ('P95','P99','Commit5'):
            ref = old.loc[method]
            np.testing.assert_allclose([DURATION if j is None else t[j],base+net(j)],
                                       [ref.cut,ref.joint],atol=1e-8)
        stop = j is not None and t[j]<=LIMIT+1e-9
        row = dict(**meta,rule=method,stop=int(stop),full=base,net=net(j) if stop else 0.,
                   work=1.-.75*(DURATION-t[j])/(DURATION-.6) if stop else 1.)
        if method=='P99':
            row.update(timing)
        rows.append(row)
        if not stop:
            continue
        k = info['winner']
        section = slice(j,j+HOLD)
        row['net_hard'] = (ok[k,j:].sum()-active[j:].sum())/500.
        row['net_yaw'] = ((y[k,j:]<=YAW).sum()-(y[4,j:]<=YAW).sum())/500.
        row['net_yaw_hard'] = ((y[k,j:]<=YAW).sum()-(active_yaw[j:]<=YAW).sum())/500.
        row['ever_flip'] = int((lead[j:]!=k).any())
        if method=='P99' and meta['bank']=='current' and meta['file'] in EXAMPLES:
            EXAMPLES[meta['file']] = pd.DataFrame(dict(file=meta['file'],t=t,cut=t[j],
                weight=softmax(-q[:,:,19],axis=0)[k],fixed=np.degrees(y[k]),
                online=np.degrees(y[4]),best=np.degrees(y[:4].min(axis=0)),
                hit_keep=ok[4].astype(int),hit_cut=ok[k].astype(int)))
        labeled = valid[section].all()
        row.update(**info,at=t[j],labeled=int(labeled))
        if not labeled:
            continue
        yo = (y[:,j]<=YAW)&((y[:,section]**2).mean(1)<=YAW**2)
        po = (d[:,j]<=DIST)&((d[:,section]**2).mean(1)<=DIST**2)
        both = yo&po
        if method=='P99':
            row['later_lead'] = first_valid(by_leader(both_all)&(ix>j))
            row['later_yaw'] = first_valid(by_leader(yo_all)&(ix>j))
            row['later_same'] = first_valid(both_all[k]&(ix>j))
            row['later_any'] = first_valid(both_all.any(0)&(ix>j))
            assert both[k]==by_leader(both_all)[ix==j].item()
        strict = ok[:,section].all(1)
        # The original live-handoff labels must agree for every measured stop.
        label = outcome(data[k],gt,np.array([j]))[:,0]
        assert tuple(label[[0,1,6,7]])==(both[k],strict[k],not yo[k],not po[k])
        for prefix,a in [('yaw',yo),('xy',po),('joint',both)]:
            row[prefix+'_bad'] = int(not a[k])
            row[prefix+'_any'] = int(a[:4].any())
            row[prefix+'_mix'] = int(a[4])
        row.update(strict_bad=int(not strict[k]),yaw_deg=np.degrees(y[k,j]),xy_m=d[k,j],
                   other_best_deg=np.degrees(y[:4,j].min()),mix_deg=np.degrees(y[4,j]),
                   yaw_rmse=np.degrees(np.sqrt((y[k,section]**2).mean())),
                   xy_rmse=np.sqrt((d[k,section]**2).mean()))
    return rows


EXAMPLES = dict.fromkeys(['main_walk_walk2_0','main_star75_ell_s3_75'])


def main():
    lock()
    prior = pd.read_csv(HERE.parent/'heading_review/evidence/wide.csv')
    prior = prior[prior.method=='Unified'].set_index('file').joint
    rows = []
    roster = pd.read_csv(UNIFIED/'evidence/roster.csv',keep_default_na=False)
    for r in roster.itertuples():
        meta = dict(bank='current',file=r.file,panel=r.panel,dataset=r.dataset,
                    unit=r.unit,site=r.site,name=r.name,start=r.start)
        root = UNIFIED/'results'
        f = root/'expanded'/(r.file+'.npz')
        with np.load(f if f.exists() else root/'bank'/f.name) as data:
            q = data['wide']
        with np.load(root/'inputs'/f.name) as data:
            gt = data['truth']
        rows.extend(score(q,gt,meta,prior[r.file]))
    print('Validated 548 no-cue windows',flush=True)
    old = pd.read_csv(SCOPE/'evidence/prune.csv').set_index(['panel','site','name','start','method']).sort_index()
    for key,_,_,gt in cases():
        f = '_'.join(map(str,key))
        ref = old.loc[key]
        meta = dict(bank='fixed',file=f,panel=key[0],dataset=ref.dataset.iloc[0],
                    unit=key[2],site=key[1],name=key[2],start=key[3])
        with np.load(SCOPE/'results/traces'/(f+'.npz')) as data:
            rows.extend(score(data['tracks'],gt,meta,ref.full.iloc[0],ref))
    events = pd.DataFrame(rows)
    assert len(events)==548*9+192*8
    assert not events.duplicated(['bank','file','rule']).any()
    events.to_csv(E/'events.csv',index=False,float_format='%.12g')
    assert all(frame is not None for frame in EXAMPLES.values())
    pd.concat(EXAMPLES.values()).to_csv(E/'examples.csv',index=False,float_format='%.10g')
    print('Validated 192 fixed windows and all 576 legacy cuts and J scores')


if __name__=='__main__':
    main()
