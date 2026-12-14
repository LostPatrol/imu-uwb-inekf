"""Archive replay with analytically integrated vertical rotation and matched sigma rules."""
from pathlib import Path
import sys,math,time,types
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
D=Path(__file__).resolve().parent
OUT=D/'evidence'
sys.path.insert(0,str(D.parent/'output_lift'))
from study import (HOLD,DT,Q,predict,initial,retract,assess,grid,moments,rot,sk,observation,project)
import common as cm
from shift import NEW
from scipy.spatial.transform import Rotation

files={'M'+p.stem[5]+p.stem[-1]:p for p in sorted(Path('E:/datasets/dataset/flight-dataset/csv-data').glob('*/*manual*.csv'))}
assert len(files)==7
OLD=HOLD+NEW
EXTRA=[f'V{i}{j}' for i in range(1,5) for j in [2,3]]+list(files)+['D12','D13','D21','D22','D23']

def raw(name):
    if name in OLD:
        return cm.raw(name)
    if name.startswith('D'):
        u,y,x,R,A=cm.my.load(name[1]+'-'+name[2],'Dogman')
        return u[:,:4],u[:,[0,4,5,6]],y,np.c_[x[:,:4],R.as_quat()],A,cm.my.ARM,.025
    root=Path('E:/datasets/dataset/flight-dataset')
    f=files.get(name,root/'csv-data'/('const'+name[1])/(f'const{name[1]}-trial5-tdoa{name[2]}'+('-traj1' if name[1]=='4' else '')+'.csv'))
    tab=pd.read_csv(f)
    def cols(s):
        x=tab[s.split()].dropna().to_numpy(float)
        return x[np.argsort(x[:,0],kind='stable')]
    y=cols('t_tdoa idA idB tdoa_meas')
    if 'tdoa2' in f.stem:
        y=y[(y[:,2]-y[:,1])%8==1]
    A=np.load(root/'survey-results'/('anchor_const'+name[1]+'.npz'))['an_pos']
    return (cols('t_acc acc_x acc_y acc_z'),cols('t_gyro gyro_x gyro_y gyro_z'),y,
            cols('t_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw'),A,cm.k.LEVER,.22 if name[1]=='4' else .14)

# Reuse the frozen reader with a private data source. Do not patch the shared module.
data=types.FunctionType(cm.data.__wrapped__.__code__,dict(vars(cm),raw=raw))

@njit(cache=True)
def cf(s):
    t=s*s
    e=np.exp(-.5*t)
    A=math.sqrt(np.pi/2)*math.erf(s/np.sqrt(2))/s
    F=s*s*A+np.expm1(-.5*t)
    F2=2*s*math.sqrt(np.pi/2)*math.erf(np.sqrt(2)*s)+np.expm1(-2*t)
    B=.5*F2/t
    C=(2*F-.5*F2)/t
    B2=-.5*np.expm1(-2*t)/t
    C2=(-2*np.expm1(-.5*t)+.5*np.expm1(-2*t))/t
    if s<.001:
        C=t*(.25-.125*t)
        C2=t*(.75-.625*t)
    return e,A,-np.expm1(-.5*t)/s,B,C,B2,C2

@njit(cache=True)
def yaw_stats(P,W,g):
    s=np.sqrt(P[2,2])
    h=P[:,2].copy()/s
    V=P@W.T
    b=W@h
    e,A,k,B,C,B2,C2=cf(s)
    x=np.array([g[0],g[1],0.])
    y=np.array([g[1],-g[0],0.])
    z=np.array([0.,0.,g[2]])
    bx,by,bz=b@x,b@y,b@z
    mu=k*by
    u=V@(A*x+z)+h*((e-A)*bx)
    S=W@V
    var=(B*(x@S@x)+C*(y@S@y)+z@S@z+2*A*(x@S@z)
        +(B2-B)*bx*bx+(C2-C)*by*by+2*(e-A)*bx*bz-mu*mu)
    return mu,var,u

@njit(cache=True)
def ut(R,x,P,y,A,l,t,alpha,beta):
    a,b,W=project(R,x,y,A,l,t,6)
    V=P@W.T
    C=np.linalg.cholesky(W@V)
    h=np.sqrt(b@b)-np.sqrt(a@a)
    rad=alpha*np.sqrt(6.)
    m,v=0.,0.
    cross=np.zeros(6)
    for j in range(6):
        for sign in [-rad,rad]:
            phi=sign*np.array([C[1,j],C[2,j],C[0,j]])
            d=rot(phi)[1].T@(sign*C[3:,j])
            e=np.linalg.norm(b+d)-np.linalg.norm(a+d)-h
            m+=e
            v+=e*e
            cross[j]+=sign*e
    c=.5/(rad*rad)
    m*=c
    return h-y[3]+m,v*c+(beta-alpha*alpha)*m*m,V@np.linalg.solve(C.T.copy(),c*cross)

@njit(cache=True,nogil=True)
def run(R,x,P,U,Y,idx,A,l,r,mode,nodes,weights,stride):
    state=np.full((len(U)+1,21),np.nan)
    state[0,:9]=R.flatten()
    state[0,9:]=x
    reject=0
    for i in range(len(U)):
        R,x,F=predict(R,x,U[i])
        P=F@P@F.T+Q
        for j in range(idx[i],idx[i+1]):
            y=Y[j]
            t=(i+1)*DT
            if mode<3:
                f,H=observation(R,x,y,A,l,t)
                if mode==2:
                    _,_,W=project(R,x,y,A,l,t,3)
                    m,v,u=yaw_stats(P,W,H[6:9].copy())
                    f+=m
                else:
                    u=P@H
                    v=H@u
            elif mode<5:
                a,b=(.5,2.) if mode==3 else (1.,0.)
                f,v,u=ut(R,x,P,y,A,l,t,a,b)
            else:
                f,v,u=moments(R,x,P,y,A,l,t,3 if mode==5 else 2,nodes,weights,stride)
            nis=f*f/(v+r)
            if nis>25:
                reject+=1
                continue
            den=v+r*max(1.,np.sqrt(nis)/2)
            gg=int(mode!=0)
            R,x,G=retract(R,x,-u*(f/den),gg,gg)
            P=G@(P-np.outer(u,u)/den)@G.T
            P=.5*(P+P.T)
        if not np.isfinite(P).all() or not np.isfinite(x).all() or np.linalg.norm(x[3:6])>1.e3:
            break
        state[i+1,:9]=R.flatten()
        state[i+1,9:]=x
    return state,reject

def one(name,d,a,arm):
    args=(*initial(d,a),*(d[k] for k in ('U','Y','idx','A','l','r')))
    tic=time.perf_counter()
    if arm.startswith('K'):
        import manifold
        s,n=manifold.ukf(*args,arm!='KA',arm!='KN',.1 if arm=='KS' else .25)
    else:
        s,n=run(*args,['EE','L','Y','UT','CK','F','G'].index(arm),*grid(6,9,2),8)
    return dict(name=name,angle='natural' if a is None else str(a),arm=arm,reject=n,
                seconds=time.perf_counter()-tic,**assess(d,s))

def batch(items,arms,tag,angles=None):
    tic=time.monotonic()
    d=data('T13')
    one('T13',d,None,arms[0])
    if angles is None:
        angles=[None]+list(range(-150,181,30))
    def rec(name):
        d=data(name)
        rows=[one(name,d,a,m) for a in angles for m in arms]
        print(name,round(time.monotonic()-tic,1),flush=True)
        return rows
    with ThreadPoolExecutor(5) as pool:
        df=pd.DataFrame(sum(pool.map(rec,items),[]))
    df.to_csv(OUT/(tag+'.csv'),index=False,float_format='%.12g')
    print(df.groupby([df.angle=='natural','arm']).capture.mean(),flush=True)

if __name__=='__main__':
    job=sys.argv[1]
    if job=='core':
        batch(EXTRA,['EE','L','Y','UT','CK'],'new')
        batch(OLD,['Y','UT','CK'],'old')
    if job=='full':
        batch(EXTRA,['F','G'],'integrate')
    if job=='ukf':
        batch(EXTRA,['KG','KA'],'ukf_new')
        batch(OLD,['KG','KA'],'ukf_old')
    if job=='check':
        batch(EXTRA,['KN','KS'],'sensitivity')
