"""Independent identity checks on recorded IMU segments and audit of archived results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'evidence'


def archived():
    df = pd.read_csv(OUT/'results.csv')
    m = df.query("source=='ALL' and phase=='first' and mode=='bank'").set_index('arm')
    assert m.loc['GG','n']==71407 and m.loc['GG','hbad']==2294 and m.loc['EE','hbad']==2096
    s = pd.read_csv(OUT/'stress.csv')
    a = pd.read_csv(OUT/'exclusion.csv')
    assert len(s)==(a.margin>1.e-7).sum() and a.eqerr.max()<1.e-7
    assert ((s.h+.00001<s.required) <= (s.nviol>0)).all()
    d = pd.read_csv(OUT/'decisions.csv.gz')
    assert len(d)==7655*2*8
    assert not d.duplicated(['record','t','arm','mode']).any()
    for arm in ('GG','EE'):
        f = d[(d.arm==arm)&(d['mode']=='finite')]
        assert (f.active==(f.score>np.log(1200.))).all()
        assert ((f['shift']>.2).sum()==(a.arm==arm).sum()//3)
        old = d[(d.arm==arm)&(d['mode']=='bank')]
        assert (old.after==old.hbad).all()
    print('archive checks OK')


def numerical():
    from stream import ARMS,read,samples,arguments,follow,rotation,norm
    from finite import G,trajectory,preintegrate,window,leverage,profile,solve,equations
    from exclude import lower_rotation
    from stress import budget
    rng = np.random.default_rng(3245)
    log = []
    seen = set()
    for i in range(143):
        d = read(i)
        if d.source in seen:
            continue
        seen.add(d.source)
        tr = read(i,'trial')
        for j,t in enumerate(samples(d)[:20]):
            k = 100*t-110
            imu = d.imu[k-200:k]
            tau = .01*np.arange(-200,1)
            z = preintegrate(imu,d.lever)
            R = rotation(rng.normal(size=3))[0]
            v,p = rng.normal(size=(2,3))
            st = np.zeros((1,26))
            st[0,:15] = np.r_[R.ravel(),v,p]
            actual = trajectory(st,imu,d.lever,True)[0][:,0]
            predicted = p+tau[:,None]*v+.5*tau[:,None]**2*G+z@R.T
            err = np.max(norm(predicted-actual))
            st[0,15:21] = [.015,0,0,0,0,.15]
            biased = trajectory(st,imu,d.lever,True)[0][:,0]
            assert (norm(biased-actual)[::-1]<=budget(imu,d.lever,.15,.015)+1.e-10).all()
            # Construct the maximizing pair for the exact finite target ratio.
            F,C,X,mu,sd = profile(tau,z)
            f = np.array([1.,-mu/sd])
            r = -f@C
            M = X.T@X/len(X)
            M = np.trace(M)*np.eye(3)-M
            L = np.linalg.cholesky(M)
            W = np.linalg.inv(L.T)
            B = (r@r)*np.eye(3)-np.outer(r,r)
            u = W@np.linalg.eigh(W.T@B@W)[1][:,-1]
            u /= norm(u)
            R2 = R@rotation((np.pi-.001)*u)[0]
            rot = R2-R
            Y = X@rot.T
            h = rot@r
            dB = np.outer(f,h)*(norm(Y)**2).mean()/(h@h)
            ratio = norm(f@dB+h)/np.sqrt(np.mean(norm(F@dB+Y)**2))
            exact = leverage(X,f,r)
            bound = abs(ratio/exact-1.)
            # The linear functional on SO(3) has the same minimum as the closed SVD formula.
            A = rng.normal(size=(3,3))
            U,s,V = np.linalg.svd(A)
            low = lower_rotation(A)
            assert abs(np.linalg.det(low)-1.)<1.e-10
            assert abs(np.sum(A*low)+sum(s[:2])-np.sign(np.linalg.det(A))*s[2])<1.e-10
            # Recompute each chosen prefix with all future packets and IMU physically removed.
            import types
            keys = vars(d).copy()
            m = np.searchsorted(d.idx,k+50,side='right')
            for key in ['idx','y','a','b','pair']:
                keys[key] = keys[key][:m]
            keys['imu'] = d.imu[:k+50]
            cut = types.SimpleNamespace(**keys)
            w = window(cut,k)
            path = follow(cut,arguments(cut,'R'),'GG',k,k+50,*w['finite'])
            prefix = np.max(np.abs(path-tr.GG_finite[j,:11]))
            # Differentiate the radio objective in centered coordinates.
            x = w['initial']
            args = w['grav'],w['design'],*w['args'],9
            _,_,rhs = equations(x,*args)
            u = rng.normal(size=9)
            def value(step):
                y = x.copy()
                y[:2] += step*u[:6].reshape(2,3)
                y[2:] = rotation(step*u[6:])[0]@x[2:]
                return equations(y,*args)[0]
            check = abs((value(1.e-6)-value(-1.e-6))/2.e-6+rhs@u)/(1+norm(rhs)*norm(u))
            log.append(dict(record=i,t=t,source=d.source,trajectory=err,sharp=bound,prefix=prefix,gradient=check))
    z = np.zeros((3,3))
    assert np.isinf(leverage(z,np.ones(2),np.ones(3)))
    assert abs(leverage(z,np.ones(2),np.zeros(3))-np.sqrt(2.))<1.e-10
    rows = pd.DataFrame(log)
    print(rows.max(numeric_only=True))
    assert rows.trajectory.max()<1.e-10 and rows.sharp.max()<1.e-7
    assert rows.prefix.max()<1.e-10 and rows.gradient.max()<1.e-6
    rows.to_csv(OUT/'checks.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    archived()
    if '--raw' in sys.argv:
        numerical()
