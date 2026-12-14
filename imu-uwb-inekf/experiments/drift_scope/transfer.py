"""Replay the archived equations and two previously specified controls."""
from panel import *

@njit(cache=True)
def kernel(times,ii,rr,U,Y,A,X,P,geom,refresh,variance=SD2):
    b = np.zeros(6)
    Xh,Ph = X.copy(),P.copy()
    rejects,kept = 0,False
    last,pair = 0.,np.nan
    out = np.empty((len(times)-1,4))
    for k in range(len(times)-1):
        i,j,t = ii[k],rr[k],times[k+1]
        if i>=0:
            Xh,Ph = f.predict(X,P,b,U[i,1:],t-last)
            last = t
            X,P = Xh,Ph
        if j>=0:
            X,P,b,ok = f.correction(Xh,Ph,b,Y[j,1:],A,variance,geom,0,ARM)
            rejects += int(not ok)
            if j==1:
                pair = np.arctan2(X[1,0],X[0,0])
                kept = rejects==0
            if refresh:
                Xh,Ph = X, P
        out[k,0] = np.arctan2(X[1,0],X[0,0])
        out[k,1:4] = X[:3,4]
    return out,pair,kept,rejects

def evaluate(d,frame,mode):
    X,P,A = setup(d,frame,'native' if mode in ('group','consistent_group') else 'physical')
    out,pair,ok,reject = kernel(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,
                                int(mode in ('consistent','consistent_group')),mode=='refresh')
    ids = np.searchsorted(d['t'][1:],TICKS,side='right')-1
    assert np.isfinite(out).all() and np.isfinite(pair)
    return pair,ok,out[ids,0],out[ids,1:],reject

def audit(d,frame=0.):
    X,P,A = setup(d,frame,'physical')
    est = author.InEKF(X,P,np.zeros(6))
    est.t_uv = ARM.copy()
    est.w_tdoa = np.array([np.sqrt(SD2)])
    ref,pair,keep,rejects = kernel(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,0,False)
    last,err = 0.,0.
    for k,t in enumerate(d['t'][1:]):
        i,j = d['ii'][k],d['rr'][k]
        if i>=0:
            est.predict(d['imu'][i,1:],t-last)
            last=t
        if j>=0:
            est.correct(d['radio'][j,1:],A)
        err = max(err,np.max(abs(ref[k]-np.r_[yaw(est.X),est.X[:3,4]])))
    assert est.rej_cnt==rejects and err<1.e-6
    return err

def worker(rec):
    rows=[]
    for meta,d in windows(*rec):
        if d is None:
            rows.append(dict(**meta,method='unscored'))
        else:
            for mode in ['physical','group','consistent','refresh','consistent_group']:
                rows.append(score(d,meta,mode,evaluate))
    return rows

if __name__=='__main__':
    import warnings
    warnings.simplefilter('ignore',DeprecationWarning)
    checks=[]
    for rec in [RECORDS[0],RECORDS[-3]]:
        m,d = next(windows(*rec))
        for frame in [0.,-2*m['yaw0']]:
            checks.append(dict(**m,frame=frame,err=audit(d,frame)))
    print('direct class max',max(r['err'] for r in checks))
    pd.DataFrame(checks).to_csv(E/'direct.csv',index=False)
    execute(worker,'transfer')
