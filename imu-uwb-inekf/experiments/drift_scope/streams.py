"""Read all previously evaluated Myhal sessions with frozen calibration."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation,Slerp
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = HERE/'evidence'
TOOLS = ROOT/'agent/codex/drift_scope'
DATA = Path('E:/datasets/myhal/uwb_csv_dataset')
ARM = np.array([0.,.03,0.])
SD2 = .025
DEVICES = ['Antman','Batman','Catman','Dogman','Emuman']
RECORDS = [(f'{i}-{j}',n) for i,j in [(1,2),(1,3),(2,1),(2,2),(2,3)]
           for n in (DEVICES if i==1 else DEVICES[1::2]+['Emuman'])]
sys.path.insert(0,str(HERE.parent/'capture_audit'))
from inputs import initial,rz,yaw,verify,author
from kernels import f,njit

def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))

@lru_cache(maxsize=2)
def load(session,name):
    i,j = session.split('-')
    loc = DATA/f'myhal_data_{i}'
    directory = loc/(('five_trackers_data' if i=='1' else 'trial')+j)
    anchors = np.loadtxt(loc/f'myhal_survey_results_{i}.txt',delimiter=',',usecols=(1,2,3))
    imu = pd.read_csv(directory/f'{name}_raw_imu_data.csv').iloc[:,[0,15,16,17,11,12,13]].to_numpy(float,copy=True)
    r = pd.read_csv(directory/f'{name}_raw_tdoa_data.csv')
    ids = [r[x].str.extract(r'anchor_(\d+)',expand=False).astype(int) for x in ('anchor_i','anchor_j')]
    z = np.c_[r.rosbag_timestamp,*ids,r.data.str.strip('(), ').astype(float)]
    gt = pd.read_csv(directory/f'vicon_{name}_tracker_{name}_tracker.csv').iloc[:,[0,7,8,9,10,11,12,13]].to_numpy(float,copy=True)
    gt = gt[np.isfinite(gt).all(1)&(np.linalg.norm(gt[:,4:],axis=1)>.95)]
    imu,z,gt = [x[np.unique(x[:,0],return_index=True)[1]] for x in [imu,z,gt]]
    cal = pd.read_csv(E/'myhal_calibration.csv').set_index('name').loc[name]
    def vec(k,n=3):
        return cal[[k+str(q) for q in range(n)]].to_numpy(float)
    imu[:,1:4] = (imu[:,1:4]-vec('ba'))/9.81
    imu[:,4:] = np.degrees(imu[:,4:]-vec('bg'))
    gt[:,0] -= cal.lag
    R = Rotation.from_quat(gt[:,4:])*Rotation.from_quat(vec('q',4))
    return imu,z,gt,R,anchors

if __name__=='__main__':
    for sess,name in RECORDS:
        u,z,x,R,A = load(sess,name)
        y = np.degrees(yaw(R.as_matrix()))
        print(sess,name,*[round(a[-1,0],1) for a in [u,z,x]],round(len(u)/u[-1,0]),round(len(z)/z[-1,0]),np.round([y[0],y.min(),y.max()],1),round(abs(y)>90 if np.ndim(y)==0 else np.mean(abs(y)>90),2))
