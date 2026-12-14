"""Frozen, shared real-record model. No imports of production filters."""
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares
from numba import njit

HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
TMP=HERE.parents[2]/'agent/codex/basin_audit'
TMP.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE.parent/'split_handoff'/'util'))
import kernel as k
sys.path.insert(0,str(HERE.parent/'drift_scope'))
import streams as my
sk=k.skew
rot=k.rotation_terms
DT=.02
DEV=['C1','C2','M1','M2','M3','B']
HOLD=[f'T{i}{j}' for i in range(1,5) for j in (2,3)]+['B12','B13','B21','B22']
ANGLES=list(range(-150,181,30))+[-170,170]
SD=np.repeat([1.,.7,.5,.02,.2],3)
SD[:3]=[.08,.08,2.]
# White intensities consistent with .1 and 2 per 100 Hz sample. Integrated white acceleration.
Q=np.diag(np.repeat([.01**2*DT,.2**2*DT,.2**2*DT**3/3,.0001**2*DT,.001**2*DT],3))
Q[3:6,6:9]=Q[6:9,3:6]=np.eye(3)*.2**2*DT**2/2
Z=np.array([0.,0.,1.])

def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi

def basis(rpy):
    """Columns map additive RPY at the current attitude to left world rotation."""
    _,p,y=rpy
    return np.array([[np.cos(y)*np.cos(p),-np.sin(y),0.],
                     [np.sin(y)*np.cos(p),np.cos(y),0.],[-np.sin(p),0.,1.]])

def raw(name):
    if name.startswith('B'):
        session='2-3' if name=='B' else name[1]+'-'+name[2]
        u,y,x,R,A=my.load(session,'Batman')
        return u[:,:4],u[:,[0,4,5,6]],y,np.c_[x[:,:4],R.as_quat()],A,my.ARM,.025
    file={'C1':'const1-trial4-tdoa2','C2':'const2-trial4-tdoa3'}.get(name)
    if name.startswith('M'):
        file='const4-trial7-tdoa2-manual'+name[1]
    if name.startswith(('T','U')):
        trial=6 if name.startswith('T') else 2
        file=f'const{name[1]}-trial{trial}-tdoa{name[2]}'+('-traj1' if name[1]=='4' else '')
    layout=file.split('-')[0]
    root=Path('E:/datasets/dataset/flight-dataset')
    f=pd.read_csv(root/'csv-data'/layout/(file+'.csv'))
    def read(cols):
        a=f[cols.split()].dropna().to_numpy(float)
        return a[np.argsort(a[:,0],kind='stable')]
    a=read('t_acc acc_x acc_y acc_z')
    g=read('t_gyro gyro_x gyro_y gyro_z')
    y=read('t_tdoa idA idB tdoa_meas')
    if 'tdoa2' in file:
        y=y[(y[:,2]-y[:,1])%8==1]
    x=read('t_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw')
    A=np.load(root/'survey-results'/('anchor_'+layout+'.npz'))['an_pos']
    return a,g,y,x,A,k.LEVER,.22 if layout=='const4' else .14

@lru_cache(maxsize=8)
def data(name):
    a,g,y,x,A,l,r=raw(name)
    t0=max(a[0,0],g[0,0],y[0,0])
    start=t0+.6
    times=np.arange(1001)*DT
    assert min(a[-1,0],g[-1,0],y[-1,0],x[-1,0])>=start+20
    def sample(arr,t):
        return np.column_stack([np.interp(t,arr[:,0],column) for column in arr[:,1:].T])
    tt=start+times[1:]-.5*DT
    imu=np.c_[np.radians(sample(g,tt)),sample(a,tt)*9.81]
    prefix=t0+np.arange(61)*.01
    u=sample(a,prefix)
    v=sample(g,prefix)
    z=u[:21].mean(axis=0)
    R=Rotation.align_vectors([Z],[z/np.linalg.norm(z)])[0].as_matrix()
    b=np.zeros(6)
    if np.max(abs(np.linalg.norm(u,axis=1)-1))<.05 and np.max(np.linalg.norm(v,axis=1))<2:
        b[:3]=np.radians(v.mean(axis=0))
    obs=y[(y[:,0]>=t0)&(y[:,0]<=start)]
    def fun(pv):
        q=pv[:3]+(obs[:,0:1]-start)*pv[3:]
        d=[np.linalg.norm(q-A[obs[:,i].astype(int)],axis=1) for i in (1,2)]
        return (d[1]-d[0]-obs[:,3])/.4
    pv=least_squares(fun,np.r_[A.mean(0),np.zeros(3)],loss='huber',f_scale=2).x
    base=np.r_[Rotation.from_matrix(R).as_euler('xyz'),pv[3:],pv[:3]-R@l,b]
    Y=y[(y[:,0]>start)&(y[:,0]<=start+20)].copy()
    Y[:,0]-=start
    idx=np.searchsorted(Y[:,0],times,side='right')
    x=x[np.unique(x[:,0],return_index=True)[1]]
    assert x[0,0]<=start
    ref=Slerp(x[:,0],Rotation.from_quat(x[:,4:]))(start+times).as_matrix()
    pos=sample(x[:,:4],start+times)
    yaw=np.arctan2(ref[:,1,0],ref[:,0,0])
    return dict(name=name,start=start,U=imu,Y=Y,idx=idx,A=A,l=l,r=r,base=base,
                yaw=yaw,pos=pos,ref=ref,t=times)

def initial(d,angle,sd=2.):
    x=d['base'].copy()
    if angle is not None:
        x[2]=wrap(d['yaw'][0]+np.radians(angle))
    R=Rotation.from_euler('xyz',x[:3]).as_matrix()
    B=np.eye(15)
    B[:3,:3]=basis(x[:3])
    sig=SD.copy()
    sig[2]=sd
    P=(B*sig**2)@B.T
    return R,x[3:],P

@njit(cache=True)
def predict(R,x,u):
    # x = v,p,bg,ba. Left rotation and world additive position/velocity.
    w=(u[:3]-x[6:9])*DT
    a=R@(u[3:]-x[9:12])
    e,j=rot(w)
    F=np.eye(15)
    F[:3,9:12]=-R@j.T*DT
    F[3:6,:3]=-sk(a)*DT
    F[3:6,12:15]=-R*DT
    F[6:9,:3]=-sk(a)*(.5*DT**2)
    F[6:9,3:6]=np.eye(3)*DT
    F[6:9,12:15]=-R*(.5*DT**2)
    z=x.copy()
    acc=a-9.81*Z
    z[3:6]+=x[:3]*DT+acc*(.5*DT**2)
    z[:3]+=acc*DT
    return R@e,z,F

@njit(cache=True)
def observation(R,x,y,A,l,t):
    lag=y[0]-t
    arm=R@l
    q=x[3:6]+x[:3]*lag+arm
    a=q-A[int(y[1])]
    b=q-A[int(y[2])]
    da,db=np.sqrt(a@a),np.sqrt(b@b)
    g=b/db-a/da
    H=np.zeros(15)
    H[:3]=-g@sk(arm)
    H[3:6]=lag*g
    H[6:9]=g
    return db-da-y[3],H

def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(E/(name+'.csv'),index=False,float_format='%.11g')
    return df

if __name__=='__main__':
    for name in DEV+HOLD:
        d=data(name)
        print(name,d['idx'][-1],np.round([d['start'],np.degrees(d['yaw'][0]),
             np.degrees(d['base'][2]),*np.linalg.norm(d['pos'][[25,250,500,1000]]-d['pos'][0],axis=1)],3))
