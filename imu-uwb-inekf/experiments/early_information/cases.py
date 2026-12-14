"""Sensor-only inputs for the frozen 15-state experiment. No optical channels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as SO
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'basin_audit'))
import common as c
import filters as f

E = HERE/'evidence'
UTIL = Path('E:/datasets/dataset/flight-dataset')
MY = {'M'+s.replace('-', '')+n[0]: (s, n) for s, n in c.my.RECORDS}
RECS = [f'U{i}{j}{k}' for j in [2,4,6,1,3,5] for i in range(1,5)
        for k in (2,3)]+list(MY)
DT = c.DT
N = 24

def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(E/(name+'.csv'), index=False, float_format='%.13g')
    return df

def meta(name):
    domain = 'Myhal' if name in MY else ('Dev' if int(name[2])%2 == 0 else 'Test')
    return dict(name=name, domain=domain, block=name[:3])

def util_file(name):
    layout = 'const'+name[1]
    stem = f'{layout}-trial{name[2]}-tdoa{name[3]}'+('-traj1' if name[1]=='4' else '')
    return UTIL/'csv-data'/layout/(stem+'.csv')

def paths(name):
    s,n = MY[name]
    i,j = s.split('-')
    loc = c.my.DATA/f'myhal_data_{i}'
    directory = loc/(('five_trackers_data' if i=='1' else 'trial')+j)
    cal = pd.read_csv(c.my.E/'myhal_calibration.csv').set_index('name').loc[n]
    return directory,n,loc/f'myhal_survey_results_{i}.txt',cal

def raw_sensors(name):
    if name in MY:
        directory,n,survey,cal = paths(name)
        anchors = np.loadtxt(survey,delimiter=',',usecols=(1,2,3))
        imu = pd.read_csv(directory/f'{n}_raw_imu_data.csv').iloc[:,[0,15,16,17,11,12,13]].to_numpy(float,copy=True)
        q = pd.read_csv(directory/f'{n}_raw_tdoa_data.csv')
        ids = [q[x].str.extract(r'anchor_(\d+)',expand=False).astype(int) for x in ('anchor_i','anchor_j')]
        z = np.c_[q.rosbag_timestamp,*ids,q.data.str.strip('(), ').astype(float)]
        imu,z = [x[np.unique(x[:,0],return_index=True)[1]] for x in [imu,z]]
        imu[:,1:4] = (imu[:,1:4]-cal[['ba0','ba1','ba2']].to_numpy(float))/9.81
        imu[:,4:] = np.degrees(imu[:,4:]-cal[['bg0','bg1','bg2']].to_numpy(float))
        return imu[:,:4],imu[:,[0,4,5,6]],z,anchors,c.my.ARM,.025
    cols = ['t_acc acc_x acc_y acc_z','t_gyro gyro_x gyro_y gyro_z','t_tdoa idA idB tdoa_meas']
    data = pd.read_csv(util_file(name),usecols=' '.join(cols).split())
    def read(key):
        q = data[key.split()].dropna().to_numpy(float)
        return q[np.argsort(q[:,0],kind='stable')]
    a,g,y = map(read,cols)
    if name[3]=='2':
        y = y[(y[:,2]-y[:,1])%8==1]
    A = np.load(UTIL/'survey-results'/f'anchor_const{name[1]}.npz')['an_pos']
    return a,g,y,A,c.k.LEVER,.22 if name[1]=='4' else .14

def sample(block,t,end):
    arr = block[block[:,0]<=end]
    return np.column_stack([np.interp(t,arr[:,0],col) for col in arr[:,1:].T])

def data(name,n,raw=None):
    assert n in (25,100,1000)
    a,g,y,A,l,r = raw_sensors(name) if raw is None else raw
    t0 = max(a[0,0],g[0,0],y[0,0])
    start = t0+.6
    times = np.arange(n+1)*DT
    prefix = t0+np.arange(61)*.01
    u,v = [sample(block,prefix,start) for block in (a,g)]
    z = u[:21].mean(axis=0)
    R = SO.align_vectors([c.Z],[z/np.linalg.norm(z)])[0].as_matrix()
    b = np.zeros(6)
    if np.max(abs(np.linalg.norm(u,axis=1)-1))<.05 and np.max(np.linalg.norm(v,axis=1))<2:
        b[:3] = np.radians(v.mean(axis=0))
    obs = y[(y[:,0]>=t0)&(y[:,0]<=start)]
    def fun(pv):
        q = pv[:3]+(obs[:,0:1]-start)*pv[3:]
        d = [np.linalg.norm(q-A[obs[:,i].astype(int)],axis=1) for i in (1,2)]
        return (d[1]-d[0]-obs[:,3])/.4
    pv = least_squares(fun,np.r_[A.mean(0),np.zeros(3)],loss='huber',f_scale=2).x
    base = np.r_[SO.from_matrix(R).as_euler('xyz'),pv[3:],pv[:3]-R@l,b]
    imu = np.empty((n,6))
    for i,j in [(0,25),(25,100),(100,1000)]:
        if j<=n:
            tt = start+times[i+1:j+1]-.5*DT
            end = start+j*DT
            imu[i:j] = np.c_[np.radians(sample(g,tt,end)),sample(a,tt,end)*9.81]
    Y = y[(y[:,0]>start)&(y[:,0]<=start+n*DT)].copy()
    Y[:,0] -= start
    idx = np.searchsorted(Y[:,0],times,side='right')
    return dict(name=name,start=start,U=imu,Y=Y,idx=idx,A=A,l=l,r=r,base=base,t=times)

def init(d,k,count=N):
    x = d['base'].copy()
    x[2] = c.wrap(x[2]+k*2*np.pi/count)
    return c.initial({'base':x}, None)

def run(d,k,group,count=N):
    return f.run(*init(d,k,count),d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],
                 group,group,False,True,25,0,0)

def each(func, items=RECS):
    t = time.monotonic()
    first = func(items[0])
    print(items[0],round(time.monotonic()-t,2),flush=True)
    yield first
    with ThreadPoolExecutor(5) as pool:
        for i,row in enumerate(pool.map(func,items[1:]),1):
            if i%6==0 or i==len(items)-1:
                print(items[i],round(time.monotonic()-t,2),flush=True)
            yield row

def check(name):
    raw = raw_sensors(name)
    a,g,y = raw[:3]
    d = data(name,1000,raw)
    end = d['start']+20
    for n in (25,100):
        cut = d['start']+n*DT
        p = data(name,n,tuple(q[q[:,0]<=cut] for q in raw[:3])+raw[3:])
        for field,b in zip(['base','U','Y','idx'],[d['base'],d['U'][:n],d['Y'][:len(p['Y'])],d['idx'][:n+1]]):
            np.testing.assert_array_equal(p[field],b)
    def gap(q):
        return np.diff(q[(q[:,0]>=d['start']-.6)&(q[:,0]<=end),0]).max()
    return dict(**meta(name),start=d['start'],margin=min(q[-1,0] for q in (a,g,y))-end,
                accgap=gap(a),gyrogap=gap(g),ygap=gap(y),prefix=d['idx'][25],radio=d['idx'][-1])

if __name__=='__main__':
    z = save(list(each(check)),'streams')
    print(z.groupby('domain').agg({'margin':'min','prefix':'min','gyrogap':'max','accgap':'max','ygap':'max'}))
    print(z[z.margin<0])
