"""Real data adapters. All timestamps are in seconds, sensors in SI units."""
from pathlib import Path
import json
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
OUT = HERE/'evidence'
ROOT = Path('E:/datasets')
UTIL = ROOT/'dataset/flight-dataset'
STAR = ROOT/'starloc/data'
CAL = json.loads((HERE/'calibration/starloc.json').read_text())
INS = np.loadtxt(HERE/'calibration/insane.csv', delimiter=',', skiprows=1)


def names():
    yield from sorted((ROOT/'insane').glob('transition_*'))
    yield from [d for d in sorted(STAR.iterdir()) if d.name != CAL[d.name[-2:]]['name']]
    yield from sorted((UTIL/'csv-data').glob('const*/*.csv'))


def stream(df, fields):
    a = df[fields.split()].dropna().to_numpy(float)
    return a[np.argsort(a[:,0],kind='stable')]


def util(f):
    fields = ['t_acc acc_x acc_y acc_z','t_gyro gyro_x gyro_y gyro_z',
              't_tdoa idA idB tdoa_meas','t_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw']
    df = pd.read_csv(f,usecols=' '.join(fields).split())
    a,g,r,q = (stream(df,h) for h in fields)
    a[:,1:] *= 9.81
    g[:,1:] = np.radians(g[:,1:])
    if 'tdoa2' in f.stem:
        r = r[(r[:,2]-r[:,1])%8==1]
    site = f.stem.split('-')[0]
    anc = np.load(UTIL/'survey-results'/('anchor_'+site+'.npz'))['an_pos']
    return NS(source='UTIL',site=site,acc=a,gyro=g,r=r,q=q,anc=anc,diff=True,
              lever=np.array([-.01245,.00127,.0908]),sigma=np.sqrt(.13))


def star(f):
    site = f.name[-2:]
    c = CAL[site]
    i = pd.read_csv(f/'imu.csv')
    a,g = [np.c_[i.time_s-c['imu_lag'],
                i[[h+s for s in 'xyz']].to_numpy()@np.array(c['axes']).T-c[b]]
           for h,b in [('linear_acceleration_','acc_bias'),('angular_velocity_','gyro_bias')]]
    u = pd.read_csv(f/'uwb.csv').query('from_id==1')
    z = stream(u,'time_s to_id '+('range' if site=='s5' else 'range_calib'))
    z = z[np.isfinite(z[:,2])&(z[:,2]>0)]
    z[:,0] += i.time_s.iloc[0]-z[0,0]-c['radio_lag']
    if site == 's5':
        for group in np.split(z,np.flatnonzero(np.diff(z[:,0])>.001)+1):
            group[:,0] = group[-1,0]
    ids = np.array(c['ids'])
    idx = np.searchsorted(ids,z[:,1])
    assert np.all(ids[idx]==z[:,1])
    r = np.c_[z[:,0],idx,idx,z[:,2]-np.array(c['radio_bias'])[idx]]
    q = stream(i,'time_s x y z rot_x rot_y rot_z w')
    q[:,1:4] += Rotation.from_quat(q[:,4:]).apply(c['imu_origin'])
    return NS(source='STAR',site=site,acc=a,gyro=g,r=r,q=q,anc=np.array(c['anchors']),diff=False,
              lever=np.array(c['tag'])-c['imu_origin'],sigma=.15)


def insane(f):
    def read(name):
        return np.loadtxt(f/(name+'.csv'),delimiter=',',skiprows=1)
    u = read('px4_imu')
    v = read('uwb_range')
    rows,idx = np.nonzero(v[:,4:]>0)
    r = np.c_[v[rows,0],idx,idx,v[rows,idx+1]-INS[13+idx]]
    q = read('ground_truth/transition_gt_in_moap')[:,[0,1,2,3,5,6,7,4]]
    q[:,0] -= INS[0]
    return NS(source='INSANE',site=f.name,acc=u[:,:4],gyro=u[:,[0,4,5,6]],r=r,q=q,
              anc=INS[1:10].reshape(3,3),diff=False,lever=INS[10:13],sigma=.15)


def average(a,t):
    """Mean over the previous interval, holding the latest value for empty bins."""
    ix = np.searchsorted(a[:,0],t,side='right')
    assert ix[0]>0
    sums = np.vstack((np.zeros(3),np.cumsum(a[:,1:],axis=0)))
    count = np.diff(ix)
    return np.where(count[:,None]>0,np.diff(sums[ix],axis=0)/np.maximum(count,1)[:,None],
                    a[ix[1:]-1,1:])


def recovery_times(d):
    times = d.r[:,0]
    good = np.array([s for s in np.unique(times)
                     if len(np.unique(d.r[(times>s-.6)&(times<=s),1]))==3])
    return good[np.r_[True,np.diff(good)>1.05]]


def prepare(f,first=None,until=None,raw=None,seconds=30):
    if raw is None:
        raw = util(f) if f.suffix=='.csv' else insane(f) if f.name.startswith('transition') else star(f)
    d = NS(**vars(raw))
    d.name = f.stem
    d.base = max(d.acc[0,0],d.gyro[0,0])
    if d.source == 'INSANE':
        times = d.r[:,0]
        if first is None:
            first = recovery_times(d)[0]
        start = first-.6
        steps = min(int(np.ceil(100*(times[-1]-start))),int(100*(d.acc[-1,0]-start)))
        if until is not None:
            steps = min(steps,int(np.ceil(100*(until-start))))
    else:
        start = max(d.base,d.r[0,0])
        steps = int(100*seconds)
    d.start = start
    t = start+np.arange(steps+1)*.01
    assert min(d.acc[-1,0],d.gyro[-1,0])>=t[-1]
    d.t = t[60:]
    u = np.c_[average(d.acc,t),average(d.gyro,t)]
    d.imu = np.ascontiguousarray(u[60:])
    a,b,c = u[:60,:3].mean(0)
    d.tilt = Rotation.from_euler('ZYX',[0.,np.arctan2(-a,np.hypot(b,c)),np.arctan2(b,c)]).as_matrix()
    prefix = d.r[(d.r[:,0]>=start)&(d.r[:,0]<=t[60])]
    m,n = [d.anc[prefix[:,k].astype(int)] for k in (1,2)]
    def residual(q):
        dist = np.linalg.norm(q-m,axis=1)
        return (np.linalg.norm(q-n,axis=1)-dist if d.diff else dist)-prefix[:,3]
    seed = d.anc.mean(0)
    if d.source=='INSANE':
        seed[2] += np.median(prefix[:,3])
    fit = least_squares(residual,seed,loss='soft_l1',f_scale=.2)
    assert fit.success and len(prefix)>=3
    d.tag = fit.x
    r = d.r[(d.r[:,0]>t[60])&(d.r[:,0]<=t[-1])]
    d.idx = np.searchsorted(d.t,r[:,0])
    d.a,d.b = [d.anc[r[:,k].astype(int)] for k in (1,2)]
    d.y = r[:,3].copy()
    assert np.all(np.diff(d.idx)>=0) and d.idx[0]>=1
    return d


def truth(d,t,positions_only=False):
    if not hasattr(d,'unique_ref'):
        d.unique_ref = d.q[np.unique(d.q[:,0],return_index=True)[1]]
    q = d.unique_ref
    i = np.searchsorted(q[:,0],t).clip(1,len(q)-1)
    valid = (t>=q[0,0])&(t<=q[-1,0])&(q[i,0]-q[i-1,0]<=.15)
    xyz = np.column_stack([np.interp(t,q[:,0],c) for c in q[:,1:4].T])
    if positions_only:
        return valid,xyz,None
    if not hasattr(d,'interpolate_rot'):
        d.interpolate_rot = Slerp(q[:,0],Rotation.from_quat(q[:,4:]))
    rot = d.interpolate_rot(t.clip(q[0,0],q[-1,0]))
    return valid,xyz,rot
