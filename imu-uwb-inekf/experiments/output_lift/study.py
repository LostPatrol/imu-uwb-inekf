"""Offline Gaussian measurement moment replacements on archived physical replays."""
from pathlib import Path
import sys, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from numba import njit

OUT=Path(__file__).resolve().parent/'evidence'
sys.path.insert(0,str(OUT.parents[1]/'basin_audit'))
from filters import (HOLD, DT, Q, sk, rot, initial, data, assess, predict, observation,
                     retract, replay, run, ARMS)

@lru_cache(None)
def grid(dim,n,m):
    from scipy.special import roots_hermitenorm
    def rule(k):
        x,w=roots_hermitenorm(k)
        return x,w/w.sum()
    orders=([n,m,m] if dim==6 else [])+[m]*3
    a,b=zip(*(rule(k) for k in orders))
    nodes=np.array(np.meshgrid(*a,indexing='ij')).reshape(dim,-1).T.copy()
    weights=np.array(np.meshgrid(*b,indexing='ij')).reshape(dim,-1).prod(axis=0)
    assert np.allclose(nodes.T@(nodes*weights[:,None]),np.eye(dim))
    return nodes,weights

@njit(cache=True)
def project(R,x,y,A,l,t,dim):
    lag=y[0]-t
    h=R@l
    q=x[3:6]+x[:3]*lag+h
    a,b=q-A[int(y[1])],q-A[int(y[2])]
    W=np.zeros((dim,15))
    if dim==6:
        W[0,2]=W[1,0]=W[2,1]=1.
    W[-3:,:3]=-sk(h)
    for i in range(3):
        W[dim-3+i,3+i]=lag
        W[dim-3+i,6+i]=1.
    return a,b,W

@njit(cache=True)
def integrate(a,b,C,nodes,weights,mode,stride,arm):
    # C lower triangular. Each rotation block shares the same three rotation nodes.
    da,db=np.sqrt(a@a),np.sqrt(b@b)
    g=b/db-a/da
    dim=len(C)
    cross=np.zeros(dim)
    shift=0.
    second=0.
    J=np.eye(3)
    delta=np.zeros(3)
    for i in range(0,len(weights),stride):
        if dim==6:
            p=C[:3,:3].copy()@nodes[i,:3]
            phi=np.array([p[1],p[2],p[0]])
            D,right=rot(phi)
            if mode==4 or mode==5:
                delta=(D-np.eye(3)-sk(phi))@arm
            else:
                J=right.T.copy()
        M=J@C[-3:]
        for j in range(i,i+stride):
            v0,v1,v2=delta[0],delta[1],delta[2]
            for d in range(dim):
                v0+=M[0,d]*nodes[j,d]
                v1+=M[1,d]*nodes[j,d]
                v2+=M[2,d]*nodes[j,d]
            if mode==2:
                dh=g[0]*v0+g[1]*v1+g[2]*v2
            else:
                aa=(a[0]+v0)**2+(a[1]+v1)**2+(a[2]+v2)**2
                bb=(b[0]+v0)**2+(b[1]+v1)**2+(b[2]+v2)**2
                dh=np.sqrt(bb)-np.sqrt(aa)-(db-da)
            z=dh*weights[j]
            shift+=z
            second+=z*dh
            for d in range(dim):
                cross[d]+=z*nodes[j,d]
    return db-da+shift,second-shift**2,cross

@njit(cache=True)
def moments(R,x,P,y,A,l,t,mode,nodes,weights,stride):
    a,b,W=project(R,x,y,A,l,t,nodes.shape[1])
    B=P@W.T
    C=np.linalg.cholesky(W@B)
    h,v,cross=integrate(a,b,C,nodes,weights,mode,stride,R@l)
    return h-y[3],v,B@np.linalg.solve(C.T.copy(),cross)

@njit(cache=True,nogil=True)
def test(R,x,P,U,Y,idx,A,l,r,mode,nodes,weights,stride,cut):
    state=np.full((len(U)+1,21),np.nan)
    state[0,:9]=R.flatten()
    state[0,9:]=x
    reject=0
    for i in range(len(U)):
        R,x,F=predict(R,x,U[i])
        P=F@P@F.T+Q
        for k in range(idx[i],idx[i+1]):
            y=Y[k]
            if mode==0 or i>=cut:
                f,H=observation(R,x,y,A,l,(i+1)*DT)
                u=P@H
                v=H@u
            else:
                f,v,u=moments(R,x,P,y,A,l,(i+1)*DT,mode,nodes,weights,stride)
            nis=f*f/(v+r)
            if nis>25:
                reject+=1
                continue
            den=v+r*max(1.,np.sqrt(nis)/2)
            gg=int(mode!=5 and mode!=6)
            R,x,G=retract(R,x,-u*(f/den),gg,gg)
            P=G@(P-np.outer(u,u)/den)@G.T
            P=.5*(P+P.T)
        if not np.isfinite(P).all() or not np.isfinite(x).all() or np.linalg.norm(x[3:6])>1.e3:
            break
        state[i+1,:9]=R.flatten()
        state[i+1,9:]=x
    return state,reject

def one(d,angle,arm,n,m,cut=1000):
    mode=['L','D','G','F','A','EA','EF'].index(arm)
    xy=grid(3 if mode<2 else 6,n,m)
    state,reject=test(*initial(d,angle),*(d[key] for key in ['U','Y','idx','A','l','r']),
                      mode,*xy,m**3,cut)
    return dict(name=d['name'],angle='natural' if angle is None else str(angle),
                arm=arm,n=n,m=m,steps=cut,rejected=reject,**assess(d,state))

def batch(task):
    start=time.monotonic()
    archived=pd.read_csv(OUT.parents[1]/'basin_audit/evidence/online_hold.csv')
    archived=archived[(archived.guard==1)&(archived.arm=='GG')].set_index(['name','angle'])
    def record(name):
        d=dict(data(name),name=name)
        rows=[]
        for angle in ([None] if task.startswith('nat') else list(range(-150,181,30))):
            if task.endswith('check'):
                settings=[('D',0,7),('G',17,3),('F',17,3)]
            else:
                settings=[('L',0,2),('D',0,5),('G',9,2),('F',9,2)]
            for arm,n,m in settings:
                row=one(d,angle,arm,n,m)
                if arm=='L':
                    orig=archived.loc[name,row['angle']]
                    assert row['capture']==orig.capture and abs(row['J']-orig.J)<1.e-8,(row,orig)
                rows.append(row)
        print(name,round(time.monotonic()-start,1),flush=True)
        return rows
    one(dict(data('T13'),name='T13'),None,'L',0,2)
    with ThreadPoolExecutor(5) as pool:
        rows=sum(pool.map(record,HOLD),[])
    df=pd.DataFrame(rows)
    df.to_csv(OUT/(task+'.csv'),index=False,float_format='%.11g')
    print(df.groupby('arm')[['capture','J','diverged','abort']].mean())

if __name__=='__main__':
    batch(sys.argv[1])
