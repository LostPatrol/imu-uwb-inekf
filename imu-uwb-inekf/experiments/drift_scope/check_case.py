"""Post-hoc optical, gyro and archived source checks of the off-axis first window."""
from panel import *
from transfer import evaluate
import warnings

def check():
    u,z,x,R,A=load('2-3','Batman')
    t=np.arange(6,min(u[-1,0],x[-1,0])-.11,.1)
    interp=Slerp(x[:,0],R)
    W=(interp(t).inv()*interp(t+.1)).as_rotvec()/.1
    idx=np.searchsorted(u[:,0],np.array([t,t+.1]))
    omega=np.cumsum(np.vstack([np.zeros((1,3)),np.radians(u[:,4:])]),axis=0)
    meas=(omega[idx[1]]-omega[idx[0]])/(idx[1]-idx[0])[:,None]
    mask=(np.linalg.norm(W,axis=1)>.5)&(np.linalg.norm(W,axis=1)<8)
    diff=np.linalg.norm(W-meas,axis=1)
    flipped=np.linalg.norm(W-meas@rz(180),axis=1)
    early=(x[:,0]>=1)&(x[:,0]<=6)
    rows=[]
    m,d=next(windows('2-3','Batman'))
    for mode in ['physical','group']:
        X,P,A=setup(d,0.,'physical' if mode=='physical' else 'native')
        est=author.InEKF(X.copy(),P.copy(),np.zeros(6))
        est.t_uv=ARM.copy()
        est.w_tdoa=np.array([np.sqrt(SD2)])
        ref=evaluate(d,0.,mode)
        ids=np.searchsorted(d['t'][1:],TICKS,side='right')-1
        last=0.
        for k,at in enumerate(d['t'][1:]):
            i,j=d['ii'][k],d['rr'][k]
            if i>=0:
                est.predict(d['imu'][i,1:],at-last)
                last=at
            if j>=0:
                est.correct(d['radio'][j,1:],A)
            if k in ids:
                j=int(np.flatnonzero(ids==k)[0])
                err=np.degrees(wrap(yaw(est.X)-yaw(d['ref'][j])))
                delta=np.max(abs(est.X[:3,4]-ref[3][j]))
                assert delta<1.e-7 and abs(yaw(est.X)-ref[2][j])<1.e-7
                rows.append(dict(method=mode,t=TICKS[j],initial=m['yaw0'],true=np.degrees(yaw(d['ref'][j])),
                    estimate=np.degrees(yaw(est.X)),err=err,pos=np.linalg.norm(est.X[:3,4]-d['positions'][j]),
                    pos_diff=delta,ref_dx=np.max(np.linalg.norm(x[early,1:4]-d['p0'],axis=1)),
                    ref_dyaw=np.ptp(np.degrees(yaw(R[early].as_matrix()))),
                    gyro_intervals=mask.sum(),gyro_err=np.median(diff[mask]),flipped=np.median(flipped[mask])))
        assert est.rej_cnt==ref[-1]
    return pd.DataFrame(rows)

if __name__=='__main__':
    verify()
    warnings.simplefilter('ignore',DeprecationWarning)
    df=check()
    print(df.round(5).to_string(index=False))
    df.to_csv(E/'case.csv',index=False,float_format='%.12g')
    verify()
