"""Exact conditional separation and local future position design. SI units."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = HERE/'evidence'
FIG = HERE.parents[2]/'tex/active_drift'
sys.path.insert(0, str(HERE.parent/'gyro_boundary'))
import panel as g
from replay import forward, propagate, radio
I, G, dt, hat, exp, mv = g.I, g.G, g.dt, g.hat, g.exp, g.mv
arm = np.array([-.01245, .00127, .0908])
Z = np.zeros(3)


def trust(b, A):
    """Maximise ||b+A u||, ||u|| <= 1; handle the hard case and repeated roots."""
    lam, V = np.linalg.eigh(A.T@A)
    c = V.T@A.T@b
    gaps = lam[-1]-lam
    peak = gaps <= 1.e-13*max(lam[-1],1.e-16)
    z = np.divide(c, gaps, out=np.zeros_like(c), where=~peak)
    if np.linalg.norm(c[peak]) < 1.e-13*max(np.linalg.norm(c),1.e-15) and z@z <= 1.:
        z[-1] = np.sqrt(1.-z@z)
    else:
        scale = np.linalg.norm(c)
        def normdiff(t):
            return np.linalg.norm(c/(gaps+t*scale))-1
        t = brentq(normdiff, 1.e-16, 2., xtol=1.e-15)
        z = c/(gaps+t*scale)
    u = V@z
    return np.linalg.norm(b+A@u), u


def path_moments(T, d, dv, rms):
    """Piecewise constant world acceleration. Rigid-body point is the IMU."""
    s = (np.arange(round(T/dt))+.5)*dt
    assert abs(len(s)*dt-T)<1.e-10
    C = np.stack([np.ones_like(s), T-s])
    Cplus = C.T@np.linalg.inv(C@C.T)
    base = Cplus@np.stack([dv,d])/dt
    slack = len(s)*rms*rms-np.sum(base**2)
    if slack < -1.e-8:
        raise ValueError('infeasible motion budget')
    k = s*(T-s)
    q = k-Cplus@(C@k)
    return s,C,Cplus,base,np.sqrt(max(slack,0)),q/np.linalg.norm(q)


def pair_set(X1, X2, rates, d, dv, rms):
    """Same measured angular rates. Exact support factor; a1 is the reference input."""
    T = len(rates)*dt
    s,C,Cp,base,rho,q = path_moments(T,d,dv,rms)
    rel = []
    for R,v,p,bg,ba in (X1,X2):
        step = exp(dt*(rates-bg))
        mids = exp(.5*dt*(rates-bg))
        for i in range(len(s)):
            mids[i] = R@mids[i]
            R = R@step[i]
        rel.append(mids)
    D = dt*(T-s)[:,None,None]
    E = rel[1]@rel[0].transpose(0,2,1)
    f = mv(E-I,base-G)+rel[1]@(X1[4]-X2[4])
    c = X2[2]-X1[2]+T*(X2[1]-X1[1])+(D[:,:,0]*f).sum(0)
    K = (D*(E-I)).reshape(len(s),9)
    projected = (K-Cp@(C@K)).reshape(-1,3,3).transpose(1,0,2).reshape(3,-1)
    return c, rho*projected, base, rho


def worst_pair(X1,X2,rates,d,dv,rms):
    c,A,base,rho = pair_set(X1,X2,rates,d,dv,rms)
    U,S,V = np.linalg.svd(A,full_matrices=False)
    value,z = trust(c,U*S)
    return value,base+rho*(V.T@z).reshape(-1,3)


def terminal(X, imu):
    R,v,p,bg,ba = X
    w = dt*(imu[:,3:]-bg)
    steps = exp(w)
    mids = exp(.5*w)
    for i in range(len(w)):
        mids[i] = R@mids[i]
        R = R@steps[i]
    weights = dt**2*(len(w)-.5-np.arange(len(w)))
    return p+len(w)*dt*v+weights@(mv(mids,imu[:,:3]-ba)+G)


def future(T,d,dv,rms,R=I):
    """Local physical tangent, fixed nominal attitude. B(u) = B0 + sum u_i Bi."""
    s,C,Cp,base,rho,q = path_moments(T,d,dv,rms)
    k = dt*(T-s)*s
    B = np.zeros((4,3,15))
    B[0,:,:3] = -hat(d-G*T*T/2)
    B[0,:,3:6] = T*I
    B[0,:,6:9] = I
    B[0,:,9:12] = hat(k@(base-G))@R
    B[0,:,12:15] = -.5*T*T*R
    B[1:,:,9:12] = (rho*(k@q))*hat(I)@R
    return B,base,rho*q


def design(P,B):
    L = np.linalg.cholesky(P)
    M = (B@L).reshape(4,-1)
    robust,u = trust(M[0],M[1:].T)
    return robust,np.linalg.norm(M[0]),u


def group_map(v,p):
    """Map right-invariant perturbations (true=Exp(xi) estimate) to physical."""
    T = np.eye(15)
    T[3:6,:3] = -hat(v)
    T[6:9,:3] = -hat(p)
    return T


def planned(R0,p0,u,anchors,ids,idx,sd,sigma):
    """Zero innovation covariance via stacked information; independently in group coordinates."""
    F = np.eye(15)
    U = np.eye(15)
    start = group_map(Z,p0)
    D = start.copy()
    R,x = R0,np.r_[Z,p0,np.zeros(9)]
    physical,group,ys = [],[],[]
    j = 0
    for i,imu in enumerate(u,1):
        R,x,A = propagate(R,x,imu)
        F = A[:15,:15]@F
        v,p = x[:3],x[3:6]
        M = group_map(v,p)
        # Direct invariant propagation in discrete mid-point coordinates
        W = np.eye(15)
        W[3:6,:3] = dt*hat(G)
        W[6:9,:3] = .5*dt**2*hat(G)
        W[6:9,3:6] = dt*I
        W[:9,9:] = A[:9,9:15]
        W[3:6,9:]+=hat(v)@A[:3,9:15]
        W[6:9,9:]+=hat(p)@A[:3,9:15]
        U = W@U
        D = M
        while j<len(idx) and idx[j]==i:
            a,b = anchors[ids[j]]
            y,h = radio(R,x,arm,a,b,True)
            q = p+R@arm
            group.append(np.r_[-h[6:9]@hat(q),Z,h[6:9],np.zeros(6)]@U)
            physical.append(h[:15]@F)
            ys.append(y)
            j+=1
    assert j==len(idx)
    H = np.asarray(physical)/sigma
    J = np.asarray(group)/sigma
    prior = np.diag(sd**-2)
    info = prior+H.T@H
    C = F@np.linalg.solve(info,F.T)
    Ci = D@U@np.linalg.solve(start.T@prior@start+J.T@J,U.T@D.T)
    assert np.allclose(H@start,J,rtol=1.e-8,atol=1.e-9)
    assert np.allclose(F@start,D@U,rtol=1.e-8,atol=1.e-9)
    return C,Ci,info,np.array(ys),R,x
