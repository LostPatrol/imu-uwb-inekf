"""Post-hoc full IMU control on the exact same UTIL prefix. Never regroup radio packets."""
from static import HERE, DATA, STD, LEVER, VAR, OUT, yaw, degrees
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(HERE.parent/'heading_transfer'))
from protocol import m
from absolute import epoch, REMOVE_BP

MODES = {'GG':(1,1), 'GX':(1,REMOVE_BP), 'EE':(0,0), 'EP':(0,m.P_ONLY)}


def recordings():
    for path in sorted((DATA/'csv-data').rglob('*.csv')):
        df = pd.read_csv(path, nrows=2000)
        gt = df.filter(regex='^t_pose$|^pose_').dropna().to_numpy()
        z = df[['t_tdoa','idA','idB','tdoa_meas']].dropna().to_numpy()
        acc = df[['t_acc','acc_x','acc_y','acc_z']].dropna().to_numpy()
        gyr = df[['t_gyro','gyro_x','gyro_y','gyro_z']].dropna().to_numpy()
        start = min(gt[0,0], z[0,0], acc[0,0])
        end = start+.5
        z = z[z[:,0]<=end]
        gt = gt[gt[:,0]<=end]
        anchors = np.load(DATA/'survey-results'/('anchor_'+path.parent.name+'.npz'))['an_pos']
        X = np.eye(5)
        X[:3,4] = gt[0,1:4]
        X[:3,:3] = Rotation.from_quat(gt[0,4:]).as_matrix()
        truth = Rotation.from_quat(gt[-1,4:]).as_euler("xyz")[2]
        ticks = np.unique(np.r_[acc[:,0], z[:,0], start, end])
        ticks = ticks[(ticks>=start)&(ticks<=end)]
        samples = np.column_stack([np.interp(ticks, t[:,0], v) for t in (acc,gyr) for v in t[:,1:].T])
        yield path, X, truth, gt, z, anchors, ticks, samples


def run():
    stats = []
    for path, X, truth, gt, z, anchors, ticks, samples in recordings():
        imu = .5*(samples[1:]+samples[:-1])
        radios = dict(zip(np.searchsorted(ticks,z[:,0]), range(len(z))))
        for sy in (1., np.pi/12):
            std = STD.copy()
            std[2] = sy
            T = m.k.mapping(X)
            P = T@np.diag(std**2)@T.T
            for key,mode in MODES.items():
                Y,S,bias = X,P,np.zeros(6)
                n = 0
                for j,stamp in enumerate(ticks):
                    if j:
                        Y,S = m.k.predict(Y,S,bias,imu[j-1],stamp-ticks[j-1])
                    if j in radios:
                        i = radios[j]
                        Y,S,bias,k,_ = epoch(Y,S,bias,z[i:i+1],anchors,LEVER,stamp,VAR,*mode)
                        n += k
                stats.append(dict(name=path.stem, sy=sy, model=key, n=len(z), rejected=len(z)-n,
                                  change=degrees(yaw(Y)-yaw(X)), error=degrees(yaw(Y)-truth),
                                  xy=np.linalg.norm(Y[:2,4]-gt[-1,1:3]), var_z=S[2,2]))
        if len(stats)%160 == 0:
            print(path.stem, flush=True)
    t = pd.DataFrame(stats)
    t.to_csv(OUT/'dynamic.csv',index=False)
    d = t.merge(pd.read_csv(OUT/'static.csv')[['name','rest','n']],on=['name','n'])
    assert len(d)==79*8 and np.isfinite(t.error).all()
    print(d[d.rest].groupby(['sy','model']).error.agg(
        median_deg=lambda x:x.abs().median(), over15=lambda x:(x.abs()>15).sum()))


if __name__=='__main__':
    run()
