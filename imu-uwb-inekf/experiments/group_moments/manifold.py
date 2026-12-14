"""15-D UKF-M adaptation, nominal propagated mean, tangent process noise, matched gates."""
import numpy as np
from numba import njit
from common import DT, Q, rot, predict, sk
from filters import retract

@njit(cache=True)
def logvec(A):
    s=.5*np.array([A[2,1]-A[1,2],A[0,2]-A[2,0],A[1,0]-A[0,1]])
    a=np.sqrt(s@s)
    c=.5*(np.trace(A)-1.)
    if a<1e-12:
        if c<0:
            raise ValueError('pi cut')
        return s
    return s*(np.arctan2(a,c)/a)

@njit(cache=True)
def propagate(R,x,P,u,group,alpha):
    R0,y,_=predict(R,x,u)
    E=np.linalg.cholesky(P)*(alpha*np.sqrt(15.))
    stack=np.empty((30,15))
    for j in range(30):
        w=(1. if j<15 else -1.)*E[:,j%15]
        D,Jr=rot(w[:3])
        J=Jr.T if group else np.eye(3)
        dv=J@w[3:6]
        dp=J@w[6:9]
        Rs=D@R
        da=Rs@(u[3:]-x[9:12]-w[12:]) - R@(u[3:]-x[9:12])
        R2=Rs@rot((u[:3]-x[6:9]-w[9:12])*DT)[0]
        phi=logvec(R2@R0.T)
        vr=dv+DT*da
        pr=dp+DT*dv+.5*DT*DT*da
        if group:
            t=np.sqrt(phi@phi)
            W=sk(phi)
            k=1/12+t*t/720 if t<1e-3 else (1.-.5*t/np.tan(t/2))/(t*t)
            inv=np.eye(3)-.5*W+k*(W@W)
            vr=inv@vr
            pr=inv@pr
        stack[j,:3]=phi
        stack[j,3:6]=vr
        stack[j,6:9]=pr
        stack[j,9:]=w[9:]
    return R0,y,(stack.T@stack)/ (30*alpha*alpha)+Q

@njit(cache=True)
def measure(R,x,P,y,A,l,t,group,alpha):
    lag=y[0]-t
    s=R@l
    q=x[3:6]+x[:3]*lag+s
    a,b=q-A[int(y[1])],q-A[int(y[2])]
    h=np.sqrt(b@b)-np.sqrt(a@a)
    r=alpha*np.sqrt(15.)
    C=np.linalg.cholesky(P)
    m,v=0.,0.
    z=np.zeros(15)
    for j in range(9):
        for sign in [-r,r]:
            d0=sign*(C[6,j]+lag*C[3,j])
            d1=sign*(C[7,j]+lag*C[4,j])
            d2=sign*(C[8,j]+lag*C[5,j])
            if j<3:
                p=sign*C[:3,j]
                D,J=rot(p)
                d=np.array([d0,d1,d2])
                if group:
                    d=J.T@d
                d+=D@s-s
                d0,d1,d2=d
            aa=(a[0]+d0)**2+(a[1]+d1)**2+(a[2]+d2)**2
            bb=(b[0]+d0)**2+(b[1]+d1)**2+(b[2]+d2)**2
            e=np.sqrt(bb)-np.sqrt(aa)-h
            m+=e
            v+=e*e
            z[j]+=sign*e
    c=.5/(r*r)
    m*=c
    return h-y[3]+m,v*c+(2.-alpha**2)*m*m,C@(c*z)

@njit(cache=True,nogil=True)
def ukf(R,x,P,U,Y,idx,A,l,r,group,reset,alpha):
    state=np.full((len(U)+1,21),np.nan)
    state[0,:9]=R.flatten()
    state[0,9:]=x
    reject=0
    for i in range(len(U)):
        R,x,P=propagate(R,x,P,U[i],group,alpha)
        for j in range(idx[i],idx[i+1]):
            f,v,u=measure(R,x,P,Y[j],A,l,(i+1)*DT,group,alpha)
            nis=f*f/(v+r)
            if nis>25:
                reject+=1
                continue
            den=v+r*max(1.,np.sqrt(nis)/2)
            R,x,G=retract(R,x,-u*(f/den),int(group),int(group))
            P=P-np.outer(u,u)/den
            if reset:
                P=G@P@G.T
            P=.5*(P+P.T)
        if not np.isfinite(P).all() or not np.isfinite(x).all() or np.linalg.norm(x[3:6])>1.e3:
            break
        state[i+1,:9]=R.flatten()
        state[i+1,9:]=x
    return state,reject
