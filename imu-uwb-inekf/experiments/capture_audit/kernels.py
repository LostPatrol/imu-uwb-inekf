"""Event-equivalent audit kernels. Preserve stale priors and previous attitude use."""
import sys
from pathlib import Path
import numpy as np
from numba import njit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'strong_recovery/oursland'))
import fast_original as f

@njit(cache=True)
def group(t,ii,rr,imu,radio,anchors,X,P,row,gate,lever):
    bias = np.zeros(6)
    out = np.empty((len(t),12))
    out[0,:3] = X[:3,4]
    out[0,3:] = X[:3,:3].flatten()
    Xh,Ph = X.copy(),P.copy()
    last,reject = 0.,0
    for k in range(1,len(t)):
        i,j = ii[k-1],rr[k-1]
        if i>=0:
            Xh,Ph = f.predict(X,P,bias,imu[i],t[k]-last,True)
            X,P = Xh,Ph
            last = t[k]
        if j>=0:
            X,P,bias,keep = f.correction(Xh,Ph,bias,radio[j,1:],anchors,.13,row,gate,lever)
            reject += int(not keep)
        out[k,:3] = X[:3,4]
        out[k,3:] = X[:3,:3].flatten()
        if not np.isfinite(X[0,4]) or np.max(np.abs(X[:3,4]))>1e10:
            return out[:k],reject
    return out,reject

@njit(cache=True)
def eskf(t,ii,rr,imu,radio,anchors,X,P):
    """9D ESKF: rotation matrix products equal right quaternion products.
    Original uses cached previous R for acceleration, not corrected current R.
    The unit-quaternion chain rule reduces G_theta to -g^T R [lever]_x.
    """
    p,R = X[:3,4].copy(),X[:3,:3].copy()
    v,acc,omega = np.zeros(3),np.zeros(3),np.zeros(3)
    cached = R.copy()
    out = np.empty((len(t),12))
    out[0,:3] = p
    out[0,3:] = R.flatten()
    reject = 0
    noise = np.array([0.,0.,0.,4.,4.,4.,.1**2,.1**2,.1**2])
    for k in range(1,len(t)):
        dt = t[k]-t[k-1]
        i,j = ii[k-1],rr[k-1]
        if i>=0:
            acc = imu[i,:3]*9.81
            omega = imu[i,3:]*(np.pi/180)
        world = cached@acc
        world[2] -= 9.81
        p = p+v*dt+.5*world*dt**2
        v = v+world*dt
        inc = f.exp_rotation(omega*dt)
        if i>=0:
            if p[2]<0:
                p[2],v[:] = 0.,0.
            cached = R.copy()
            F = np.eye(9)
            F[:3,3:6] = dt*np.eye(3)
            F[:3,6:] = -.5*dt**2*(R@f.wedge(acc))
            F[3:6,6:] = -dt*(R@f.wedge(acc))
            F[6:,6:] = inc.T
            P = F@P@F.T
        P = P+np.diag(noise*dt**2)
        P = .5*(P+P.T)
        R = R@inc
        if j>=0:
            a,b,y = radio[j,1:]
            q = p+R@f.LEVER
            A,B = q-anchors[int(a)],q-anchors[int(b)]
            da,db = np.sqrt(A@A),np.sqrt(B@B)
            z = y-(db-da)
            g = B/db-A/da
            H = np.zeros(9)
            H[:3] = g
            H[6:] = -g@R@f.wedge(f.LEVER)
            var = H@P@H+.13
            if z*z>=25.*var:
                reject += 1
            else:
                K = P@H/var
                P = (np.eye(9)-np.outer(K,H))@P
                P = .5*(P+P.T)
                p += K[:3]*z
                v += K[3:6]*z
                R = R@f.exp_rotation(K[6:]*z)
        out[k,:3] = p
        out[k,3:] = R.flatten()
        if not np.isfinite(p[0]) or np.max(np.abs(p))>1.e10:
            return out[:k],reject
    return out,reject
