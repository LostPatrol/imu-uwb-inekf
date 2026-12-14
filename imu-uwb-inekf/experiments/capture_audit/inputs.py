"""Original queue and two scoring conventions. No modification of archived files."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
from scipy.interpolate import splrep, splev
from pyquaternion import Quaternion

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = HERE/'evidence'
TMP = ROOT/'agent/codex/capture_audit'
TMP.mkdir(parents=True, exist_ok=True)
DATA = Path('E:/datasets/dataset/flight-dataset')
ARCH = ROOT/'imu-uwb-inekf - backup/scripts'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ARCH/'estimation'))
sys.path.insert(0, str(ARCH))
from utility import praser
import inekf as author
from eskf_class import ESKF

HASHES = {'eskf_class':'56642e66cece2b95f8ced508a9c0700097129b14bb936f015127b594bab2cb3b',
          'inekf':'97142a58a203b100fc539c2581024516fa585efe3329f9fb13af8b19f58045b0',
          'main':'06e0dadb9c54afc860170887e208043beb1af9cb0bc696ef8d7ce25179a6bf52'}

def verify():
    for name,h in HASHES.items():
        assert hashlib.sha256((ARCH/'estimation'/(name+'.py')).read_bytes()).hexdigest()==h

def rz(deg):
    t = np.radians(deg)
    if deg % 90 == 0:
        c,s = np.rint([np.cos(t),np.sin(t)])
    else:
        c,s = np.cos(t),np.sin(t)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

def matrices(q):
    x,y,z,w = q.T
    return np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3)

def logs(R):
    angle = np.arccos(np.clip(.5*R.trace(axis1=1,axis2=2)-.5,-1.,1.))
    u = R-R.transpose(0,2,1)
    f = np.ones_like(angle)
    mask = ~np.isclose(angle,0.)
    f[mask] = .5*angle[mask]/np.sin(angle[mask])
    result = f[:,None]*u[:,[2,0,1],[1,2,0]]
    small = R[~mask]
    result[~mask] = small[:,[2,0,1],[1,2,0]]
    return result

def yaw(R):
    return np.arctan2(R[...,1,0],R[...,0,0])

def prepare(key,name):
    path = DATA/'csv-data'/name.split('-')[0]/(name+'.csv')
    df = pd.read_csv(path)
    truth = praser.extract_gt(df)
    acc,gyro = praser.extract_acc(df),praser.extract_gyro(df)
    radio = praser.extract_tdoa(df)
    imu = np.column_stack([acc[:,1:],*[np.interp(acc[:,0],gyro[:,0],a) for a in gyro[:,1:].T]])
    origin = min(acc[0,0],radio[0,0],truth[0,0])
    imu_t = acc[:,0]-origin
    radio = np.concatenate(praser.extract_tdoa_meas(radio[:,0]-origin,radio[:,1:4]))
    radio = radio[np.argsort(radio[:,0])]
    anchors = np.load(DATA/'survey-results'/('anchor_'+name.split('-')[0]+'.npz'))['an_pos']
    t = np.unique(np.r_[imu_t,radio[:,0]])
    def idx(times):
        x = np.full(len(t),-1,np.int64)
        stamps,ii = np.unique(times,return_index=True)
        x[np.searchsorted(t,stamps)] = ii
        return x
    ii,rr = idx(imu_t),idx(radio[:,0])
    gt = truth[:,0]-origin
    use = gt>0
    # main.py filters positions and timestamps but leaves orientation unfiltered.
    R = matrices(truth[:,4:])
    rv = logs(R)
    def smooth(a):
        return np.array([splev(t,splrep(gt[use],col,s=.5)) for col in a.T]).T
    ref_p = smooth(truth[use,1:4])
    ref_phi = smooth(rv[:use.sum()])
    ref_yaw = np.interp(t,gt,np.unwrap(yaw(R)))
    p0,q0 = truth[use,1:4][0],truth[0,4:]
    np.savez(TMP/(key+'.npz'),t=t,ii=ii,rr=rr,imu=imu,radio=radio,anchors=anchors,
             ref_p=ref_p,ref_phi=ref_phi,ref_yaw=ref_yaw,p0=p0,q0=q0,R0=R[0])
    return dict(key=key,name=name,events=len(t),seconds=t[-1],simultaneous=sum((ii[:-1]>=0)&(rr[:-1]>=0)),
                imu=sum(ii[:-1]>=0),radio=sum(rr[:-1]>=0),removed_gt=sum(~use),
                yaw0=np.degrees(yaw(R[0])),yaw1=np.degrees(np.interp(1.,t,ref_yaw)),
                x=p0[0],y=p0[1],z=p0[2],sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def load(key):
    return dict(np.load(TMP/(key+'.npz')))

def initial(d,method,offset,frame,mode='native',prior='native'):
    S = rz(frame)
    X = np.eye(5)
    X[:3,4] = S@d['p0']
    if mode=='common':
        R = rz(offset)@d['R0']
    elif method=='E':
        R = d['R0']@rz(offset)
    else:
        R = author.SO3_exp(author.SO3_log(d['R0'])+[0,0,np.radians(offset)])
    X[:3,:3] = S@R
    theta = np.diag([1.e-4,1.e-4,1.])
    if method=='E':
        P = np.diag(np.array([.1]*3+[.01]*3+[.01,.01,1.])**2)
        if prior=='physical':
            P[6:,6:] = R.T@theta@R
    else:
        P = np.diag(np.array([.01,.01,1.]+[.01]*3+[.1]*3+[.0001]*3+[.000001]*3)**2)
        if prior=='physical':
            L = np.eye(15)
            L[6:9,:3] = author.SO3_wedge(X[:3,4])
            P = L@P@L.T
    return X,P,np.ascontiguousarray(d['anchors']@S.T)

if __name__=='__main__':
    verify()
    rows = [prepare(f'M{i}',f'const4-trial7-tdoa2-manual{i}') for i in [1,2,3]]
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(E/'data.csv',index=False)
