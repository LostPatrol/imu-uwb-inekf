"""Independent multiple-shooting objective. Exact first derivatives, block-banded GN."""
from common import *
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation as SO
import time
W=np.linalg.inv(Q)

@njit(cache=True,nogil=True)
def assemble(U,Y,idx,A,l,r,base,R,X,first,B,fixed,prior_scale):
    n=len(X)
    H=np.zeros((n,15,15))
    rhs=np.zeros((n,15))
    sub=np.zeros((n,15,15))
    total=0.
    for j in range(15):
        if j!=2:
            q=first[j]-base[j]
            sig=SD[j]*prior_scale
            H[0,j,j]=1./sig**2
            rhs[0,j]=q/sig**2
            total+=(q/sig)**2
    for i in range(1,n):
        fR,fx,F=predict(R[i-1],X[i-1],U[i-1])
        D=R[i]@fR.T
        u=np.array([D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]])*.5
        a=np.sqrt(u@u)
        b=np.arctan2(a,.5*(D[0,0]+D[1,1]+D[2,2]-1.))
        phi=u*(b/a if a>1e-12 else 1.)
        V=sk(phi)
        k0=(1.-.5*b/np.tan(.5*b))/b**2 if b>1.e-4 else 1./12.+b*b/720
        JL=np.eye(3)-.5*V+k0*(V@V)
        # derivative Log(R_next * R_pred^T) wrt left increments at both knots
        F[:3]=JL.T@F[:3].copy()
        if i==1:
            F[:,:3]=F[:,:3].copy()@B
            if fixed:
                F[:,2]=0.
        e=np.empty(15)
        e[:3]=phi
        e[3:]=X[i]-fx
        z=W@e
        total+=e@z
        JF=W@F
        H[i-1]+=F.T@JF
        rhs[i-1]-=F.T@z
        H[i]=W
        H[i,:3,:3]=W[0,0]*(JL.T@JL)
        rhs[i]=z
        rhs[i,:3]=JL.T@z[:3]
        sub[i]=-JF
        sub[i,:3]=-JL.T@JF[:3].copy()
        for m in range(idx[i-1],idx[i]):
            res,h=observation(R[i],X[i],Y[m],A,l,i*DT)
            total+=res*res/r
            for p in range(9):
                rhs[i,p]+=res*h[p]/r
                for q in range(p+1):
                    H[i,p,q]+=h[p]*h[q]/r
    if fixed:
        H[0,2,2]=1.
    mat=np.zeros((15*n,30))
    for i in range(n):
        for a in range(15):
            for b in range(a+1):
                mat[i*15+b,a-b]=H[i,a,b]
            if i:
                for b in range(15):
                    mat[(i-1)*15+b,15+a-b]=sub[i,a,b]
    return total*.5,mat,rhs

def lin(d,R,X,fixed):
    rpy=SO.from_matrix(R[0]).as_euler('xyz')
    return assemble(d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],d['base'],
                    R,X,np.r_[rpy,X[0]],basis(rpy),fixed,d.get('prior_scale',1.))

def plus(R,X,v):
    u=v.reshape(-1,15)
    r=SO.from_rotvec(u[:,:3]).as_matrix()@R
    r[0]=SO.from_euler('xyz',SO.from_matrix(R[0]).as_euler('xyz')+u[0,:3]).as_matrix()
    return r,X+u[:,3:]

def solve(d,R,X,fixed=True,N=35,tol=1.e-7):
    current=lin(d,R,X,fixed)
    count=0
    for it in range(N+1):
        c,H,g=current
        step=solveh_banded(H.T,-g.ravel(),lower=True,overwrite_ab=True,check_finite=False)
        decrement=-step@g.ravel()
        if decrement<tol or it==N:
            break
        for j in range(14):
            rr,xx=plus(R,X,step*.5**j)
            candidate=lin(d,rr,xx,fixed)
            count+=1
            if candidate[0] <= c-1.e-4*decrement*.5**j:
                current=candidate
                R,X=rr,xx
                break
        else:
            break
    return R,X,dict(cost=c,dec=decrement,it=it,evals=count,converged=decrement<tol)

def seed(d,sec):
    from filters import replay
    n=int(round(sec/DT))+1
    # Position/velocity from a fresh, sensor-only replay. Orientation integrated independently.
    state=replay(d,None,'EE',True)[0][:n]
    x=state[:,9:].copy()
    if not np.isfinite(x).all():
        x=np.tile(d['base'][3:],(n,1))
    x[:,6:]=d['base'][9:]
    R=np.empty((n,3,3))
    R[0]=SO.from_euler('xyz',d['base'][:3]).as_matrix()
    inc=SO.from_rotvec((d['U'][:n-1,:3]-x[:-1,6:9])*DT).as_matrix()
    for i in range(n-1):
        R[i+1]=R[i]@inc[i]
    return R,x

def spin(R,deg):
    return SO.from_euler('z',np.radians(deg)-np.arctan2(R[0,1,0],R[0,0,0])).as_matrix()@R

if __name__=='__main__':
    d=data('C1')
    R,X=seed(d,20)
    for a in [0,180,90]:
        t=time.monotonic()
        rr,xx,info=solve(d,spin(R,a),X)
        print(a,info,time.monotonic()-t,flush=True)
