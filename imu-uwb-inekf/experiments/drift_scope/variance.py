"""Half-second sensitivity to published (not fitted) radio variances."""
from transfer import kernel
from panel import *
import warnings

def replay(d,frame,mode,var,direct):
    X,P,A=setup(d,frame,mode)
    end=np.searchsorted(d['t'],.5,side='right')
    t=d['t'][:end]
    out,*_=kernel(t,d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,0,False,var)
    if direct:
        est=author.InEKF(X.copy(),P.copy(),np.zeros(6))
        est.t_uv=ARM.copy()
        est.w_tdoa=np.array([np.sqrt(var)])
        last=0.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',DeprecationWarning)
            for k,at in enumerate(t[1:]):
                i,j=d['ii'][k],d['rr'][k]
                if i>=0:
                    est.predict(d['imu'][i,1:],at-last)
                    last=at
                if j>=0:
                    est.correct(d['radio'][j,1:],A)
                np.testing.assert_allclose(out[k],np.r_[yaw(est.X),est.X[:3,4]],atol=1.e-7,rtol=0)
    return np.degrees(wrap(out[-1,0]-np.radians(frame)-yaw(d['ref'][0])))

def worker(rec):
    rows=[]
    for m,d in windows(*rec):
        if d is None:
            continue
        case=rec==('2-3','Batman') and m['first']
        for mode in ['native','physical']:
            for var in [.01,SD2,.13]:
                a,b=[replay(d,f,mode,var,case) for f in [0.,-2.*m['yaw0']]]
                rows.append(dict(session=rec[0],device=rec[1],start=m['start'],yaw0=m['yaw0'],
                    method='group' if mode=='native' else mode,variance=var,case=case,
                    error=a,basis=abs(np.degrees(wrap(np.radians(a-b))))))
    return rows

if __name__=='__main__':
    execute(worker,'variance')
    a=pd.read_csv(E/'variance.csv')
    x=a[a.variance==SD2].merge(pd.read_csv(E/'transfer.csv'),
        on=['session','device','start','method'],validate='one_to_one')
    assert len(x)==2*299
    np.testing.assert_allclose(x.error,x['real_err0.5'],atol=1.e-7,rtol=0)
    np.testing.assert_allclose(x.basis_x,x.basis_y,atol=1.e-7,rtol=0)
    for (v,m),u in a.groupby(['variance','method']):
        err=u.error.abs()
        big=u.yaw0.abs()>90
        print(v,m,'basis, near, far, case',u.basis.median(),err[~big].median(),err[big].median(),u[u.case].error.item())
