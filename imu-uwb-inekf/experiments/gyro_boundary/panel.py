"""Physical episodes and an offline reference fit. No scoring signal enters estimation."""
from pathlib import Path
from types import SimpleNamespace
import sys, json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
ACQ=HERE.parent/'acquisition_challenge'
sys.path.insert(0,str(ACQ))
from prepare import prefix_estimate
ARC=HERE.parents[2]/'agent/codex/acquisition_challenge_20261113'
UTIL=Path('E:/datasets/dataset/flight-dataset')
OUT=HERE/'evidence'
Z=np.zeros(3)
I=np.eye(3)
G=np.array([0.,0.,-9.81])
T=np.arange(1501)/100
H=500
dt=.01

def records():
    for i in range(1,5):
        for j in (2,5):
            for k in (2,3):
                yield sorted((UTIL/'csv-data'/f'const{i}').glob(f'const{i}-trial{j}-tdoa{k}*.csv'))[0].stem
    yield from [p.name for p in sorted((ARC/'streams').glob('*_recovery'))]

def interp(t,a):
    return np.stack([np.interp(t,a[:,0],x) for x in a[:,1:].T],-1)

def util(name):
    f=pd.read_csv(UTIL/'csv-data'/name.split('-')[0]/(name+'.csv'))
    def stream(s):
        a=f[s.split()].dropna().to_numpy(float)
        return a[np.argsort(a[:,0],kind='stable')]
    a=stream('t_acc acc_x acc_y acc_z')
    g=stream('t_gyro gyro_x gyro_y gyro_z')
    r=stream('t_tdoa idA idB tdoa_meas')
    q=stream('t_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw')
    a[:,1:]*=9.81
    g[:,1:]=np.deg2rad(g[:,1:])
    start=max(x[0,0] for x in (a,g,r))
    mid=(start+min(x[-1,0] for x in (a,g,r)))/2
    if 'tdoa2' in name:
        r=r[(r[:,2]-r[:,1])%8==1]
    r=r[(r[:,0]>=mid)&(r[:,0]<=mid+15)]
    last={}; keep=[]
    for j,(t,i,k,_) in enumerate(r):
        if t-last.get((i,k),-1e10)>=.08:
            keep.append(j)
            last[i,k]=t
    r=r[keep]
    def sample(ts,limit):
        return np.c_[interp(ts,a[a[:,0]<=limit]),interp(ts,g[g[:,0]<=limit])]
    def prefix(t):
        tau=np.arange(-150,0)/100
        return prefix_estimate(tau,sample(t+tau,t-1.e-9))
    u=np.vstack([sample(mid+T[:H+1],mid+5),sample(mid+T[H+1:],mid+15)])
    q=q[np.r_[True,np.diff(q[:,0])>0]]
    anchors=np.load(UTIL/'survey-results'/('anchor_'+name.split('-')[0]+'.npz'))['an_pos']
    return SimpleNamespace(name=name,site='UTIL',a=anchors[r[:,1].astype(int)],b=anchors[r[:,2].astype(int)],
        sigma=np.full(len(r),np.sqrt(.13)),y=r[:,3],ts=r[:,0]-mid,u=u,lever=np.array([-.01245,.00127,.0908]),
        meta=prefix(mid),history=np.array(prefix(start+1.5)['gyro_bias']),mid=mid,
        truth=interp(mid+T,q[:,:4]),ref=Slerp(q[:,0]-mid,Rot.from_quat(q[:,4:])))

def absolute(name):
    path=ARC/'streams'/name
    meta=json.loads((path/'meta.json').read_text())
    a=pd.read_csv(path/'anchors.csv').set_index('anchor_id')
    r=pd.read_csv(path/'radio.csv')
    imu=pd.read_csv(path/'imu.csv').to_numpy()
    q=pd.read_csv(ARC/'scoring'/(name+'.csv')).to_numpy()
    ori=None
    if name.startswith('isas'):
        c=json.loads((ARC/'scoring/isas_walk1_calibration.json').read_text())
        gt=pd.read_csv(ARC/'streams'/meta['source_sequence']/'score/ground_truth_native.csv')
        rot=Rot.from_matrix(c['zup_from_native_rtls_rotation_matrix']) * Rot.from_matrix(c['rtls_from_vive_rotation_matrix']) * Rot.from_quat(gt[['qx','qy','qz','qw']]) * Rot.from_matrix(c['tracker_from_imu_rotation_matrix'])
        ori=Slerp(gt.t.to_numpy()+c['imu_time_minus_vive_time_s']-meta['source_start_s'],rot)
        bg=c['gyro_bias_radps']
    else:
        bg=json.loads((path.parent/name.replace('recovery','start')/'meta.json').read_text())['gyro_bias']
    return SimpleNamespace(name=name,site=meta['dataset'].upper(),a=a.loc[r.anchor_id].to_numpy(),b=None,
        sigma=r.sigma_m.to_numpy(),y=r.range_m.to_numpy(),ts=r.t.to_numpy(),
        u=np.vstack([interp(T[:H+1],imu[imu[:,0]<=5]),interp(T[H+1:],imu)]),
        lever=np.array(meta['lever_m']),meta=meta,history=np.array(bg),mid=meta.get('source_start_s',meta.get('origin_sensor_tick_s')),
        truth=interp(T,q[:,:4]),ref=ori)

def load(name):
    d=util(name) if name.startswith('const') else absolute(name)
    d.near=np.array(d.meta['gyro_bias'])
    d.zero=Z
    d.idx=np.ceil(100*d.ts-1e-9).astype(int)
    assert d.idx.min()>=0 and d.idx.max()<=1500 and np.all(np.diff(d.idx)>=0)
    d.five=np.searchsorted(d.idx,H,side='right')
    d.avg=(d.u[1:]+d.u[:-1])/2
    return d

def hat(x):
    return np.cross(np.eye(3),x[...,None,:])

def jl(x):
    a=np.linalg.norm(x,axis=-1)[...,None,None]
    A=hat(x)
    b=np.maximum(a,1e-5)
    return I+.5*np.sinc(a/(2*np.pi))**2*A+np.where(a<1e-4,1/6,(b-np.sin(b))/b**3)*(A@A)

def exp(x): return Rot.from_rotvec(x).as_matrix()
def log(R): return Rot.from_matrix(R).as_rotvec()
def angle(R): return np.degrees(np.linalg.norm(log(R),axis=-1))
def mv(A,x): return np.einsum('...ij,...j->...i',A,x)

def chain(u,bg):
    w=(u[:,3:]-bg)*dt
    C=np.empty((len(u)+1,3,3)); C[0]=I
    for k,r in enumerate(exp(w)):
        C[k+1]=C[k]@r
    D=np.concatenate(([np.zeros((3,3))],np.cumsum(-dt*C[:-1]@jl(w),0)))
    return C,D

def relative(d,bg,start=0,shift=0):
    if d.ref is None: return np.nan
    A=d.ref([T[start]+shift,15+shift]).as_matrix()
    return angle(chain(d.avg[start:],bg)[0][-1].T@A[0].T@A[1])

def predict(d,q):
    a=q-d.a[:len(q)]
    norm=np.maximum(np.linalg.norm(a,axis=1),1.e-9)
    if d.b is None: return norm,a/norm[:,None]
    b=q-d.b[:len(q)]
    dist=np.maximum(np.linalg.norm(b,axis=1),1.e-9)
    return dist-norm,b/dist[:,None]-a/norm[:,None]

def integrate(acc):
    v=np.zeros((len(acc)+1,)+acc.shape[1:])
    v[1:]=np.cumsum(dt*acc,axis=0)
    p=np.zeros_like(v)
    p[1:]=np.cumsum(.5*dt*(v[1:]+v[:-1]),axis=0)
    return p,v

def model(d,x,seed,fixed):
    # theta, v, p, ba, [bg]. Exact discrete sensitivities in the world frame.
    R=exp(x[:3])@seed
    bg=x[12:] if fixed is None else fixed
    u=d.avg[:H]
    C,D=chain(u,bg)
    C=R@C
    D=R@D
    w=(u[:,3:]-bg)*dt/2
    M=C[:-1]@exp(w)
    E=D[:-1]-.5*dt*C[:-1]@jl(w)
    f=mv(M,u[:,:3]-x[9:12])
    p,v=integrate(f+G)
    p+=x[6:9]+T[:H+1,None]*x[3:6]
    v+=x[3:6]
    arm=C@d.lever
    ii=d.idx[:d.five]
    y,h=predict(d,(p+arm)[ii])
    F=-hat(f)
    A=integrate(np.concatenate((F,-M,F@E),axis=2))[0]
    A[:,:,:3]-=hat(arm)
    A[:,:,6:]-=hat(arm)@D
    a=np.einsum('ni,nij->nj',h,A[ii])
    J=np.c_[a[:,:3]@jl(x[:3]),T[ii,None]*h,h,a[:,3:]]
    sig=d.sigma[:len(y)]
    return (y-d.y[:len(y)])/sig,J/sig[:,None],(C[-1],v[-1],p[-1],bg,x[9:12])

def solve(d,source):
    fixed=getattr(d,source,None)
    base=np.array(d.meta['R0'])
    n=d.five
    def cv(x):
        y,_=predict(d,x[:3]+T[d.idx[:n],None]*x[3:])
        return (y-d.y[:n])/d.sigma[:n]
    cv0=least_squares(cv,np.r_[d.a.mean(0),Z],loss='soft_l1',f_scale=2).x
    candidates=[]
    for yaw in (0,90,180,270):
        seed=Rot.from_euler('z',yaw,degrees=True).as_matrix()@base
        x0=np.r_[Z,cv0[3:],cv0[:3]-seed@d.lever,Z]
        sd=np.repeat([1e5,1e5,1e5, .15],3)
        sd[:3]=[.24,.24,1e5]
        if fixed is None:
            x0=np.r_[x0,Z]; sd=np.r_[sd,[.015]*3]
        L=np.diag(1/sd)
        def fun(x):
            r,J,_=model(d,x,seed,fixed)
            # Huber radio only, quadratic prior. residual mapped to square-root loss.
            z=np.sqrt(np.maximum(4*np.abs(r)-4,4))
            w=np.where(abs(r)>2,2/z,1.)
            fun.jac=np.vstack([J[:,:len(x)]*w[:,None],L])
            return np.r_[np.where(abs(r)>2,np.sign(r)*z,r),x/sd]
        fit=least_squares(fun,x0,jac=lambda x:fun.jac,x_scale='jac',max_nfev=65,ftol=1e-8)
        candidates.append((fit.cost,yaw,fit,seed))
    cost,yaw,fit,seed=min(candidates,key=lambda x:x[0])
    r,J,state=model(d,fit.x,seed,fixed)
    J*=np.sqrt(np.minimum(1,2/np.maximum(abs(r),1.e-8)))[:,None]
    B=J[:,12:]; A=J[:,:12]
    _,s,directions=np.linalg.svd(B-A@np.linalg.lstsq(A,B,rcond=1e-9)[0],full_matrices=False)
    R,v,p,bg,ba=state
    if fixed is None:
        d.profile=(fit.x.copy(),seed,directions[-1],R)
    C=R@chain(d.avg[H:],bg)[0]
    m=C[:-1]@exp((d.avg[H:,3:]-bg)*dt/2)
    end=p+10*v+integrate(mv(m,d.avg[H:,:3]-ba)+G)[0][-1]
    row=dict(name=d.name,site=d.site,source=source,cost=cost,yaw_seed=yaw,nfev=fit.nfev,
        ok=fit.success,converged=sum(int(t[2].success) for t in candidates),next_cost=sorted(t[0] for t in candidates)[1],
        p5=np.linalg.norm(p-d.truth[H]),R5=angle(R.T@d.ref(5.).as_matrix()) if d.ref else np.nan,
        drift10=relative(d,bg,H),open_end=np.linalg.norm(end-d.truth[-1]),bgx=bg[0],bgy=bg[1],bgz=bg[2],
        weak_snr=.015*s[-1],strong_snr=.015*s[0],packets=n,mid=d.mid)
    return row,state
