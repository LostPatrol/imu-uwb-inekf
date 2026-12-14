"""Only raw IMU, radio and fixed calibration enter a start."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as SO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = HERE/'evidence'
sys.path.insert(0,str(HERE.parent/'early_information'))
import cases as prev
from cases import c,f,MY,DT,N
OFFSETS = [0.,20.6,41.2]
FILES = {'U'+p.stem[5]+p.stem[-1]:p for p in sorted((prev.UTIL/'csv-data').glob('*/*manual*.csv'))}
assert len(FILES)==7
RECS = list(MY)+list(FILES)

def meta(name):
    return dict(name=name,block=name if name in FILES else name[:3],
                domain='UTIL' if name in FILES else 'Myhal')

def save(rows,key):
    df = pd.DataFrame(rows)
    df.to_csv(E/(key+'.csv'),index=False,float_format='%.16g')
    return df

def tab(name):
    return pd.read_csv(E/(name+'.csv'))

def digest(name):
    return sha256((E/(name+'.csv')).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def raw(name):
    if name in MY:
        return prev.raw_sensors(name)
    path = FILES[name]
    keys = ['t_acc acc_x acc_y acc_z','t_gyro gyro_x gyro_y gyro_z','t_tdoa idA idB tdoa_meas']
    data = pd.read_csv(path,usecols=' '.join(keys).split())
    def read(k):
        a = data[k.split()].dropna().to_numpy(float)
        return a[np.argsort(a[:,0],kind='stable')]
    a,g,y = map(read,keys)
    if 'tdoa2' in path.stem:
        y = y[(y[:,2]-y[:,1])%8==1]
    A = np.load(prev.UTIL/'survey-results'/f'anchor_const{name[1]}.npz')['an_pos']
    return a,g,y,A,c.k.LEVER,.22 if name[1]=='4' else .14

def frame(name,arr,t):
    if t:
        cutoff = max(q[0,0] for q in arr[:3])+t
        arr = tuple(q[q[:,0]>=cutoff] for q in arr[:3])+arr[3:]
    return prev.data(name,1000,arr)

def sample(q,t):
    return np.column_stack([np.interp(t,q[:,0],col) for col in q[:,1:].T])

def vqf_direction(a,g,stop,dt=.005):
    # Causal VQF 2.1.2. No future samples, magnetometers or backward pass.
    from vqf import VQF
    start = max(a[0,0],g[0,0])
    n = round((stop-start)/dt)
    t = stop-dt*np.arange(n-1,-1,-1)
    u = np.ascontiguousarray(np.radians(sample(g,t)))
    b = np.ascontiguousarray(9.81*sample(a,t))
    q = VQF(dt).updateBatch(u,b)['quat6D'][-1]
    return SO.from_quat(q[[1,2,3,0]]).as_matrix().T@c.Z

def vec2angles(v):
    return np.array([np.arctan2(v[1],v[2]),np.arctan2(-v[0],np.hypot(v[1],v[2]))])

def cropped(arr,end,length=None):
    start = end-length-1e-8 if length is not None else -np.inf
    return tuple(q[(q[:,0]>=start)&(q[:,0]<=end)] for q in arr[:3])+arr[3:]

def vec(row):
    return np.asarray([row['x'+str(j)] for j in range(15)])

def pack(name,offset,end,method,x):
    return dict(**meta(name),offset=offset,end=end,method=method,
                **{'x'+str(j):v for j,v in enumerate(x)})

def sensor_starts(name):
    from align import position_alignment
    arr = raw(name)
    first = max(q[0,0] for q in arr[:3])
    last = min(q[-1,0] for q in arr[:3])
    inventory,starts,fit = [],[],[]
    rates = {}
    for key,q in zip(['acc','gyro','radio'],arr):
        delta = np.diff(q[:,0])
        rates.update({key+'Hz':(len(q)-1)/(q[-1,0]-q[0,0]), key+'gap':delta.max(),
                      key+'half':(delta>=.5).sum(),key+'negative':(delta<0).sum()})
    for offset in OFFSETS:
        if last-first<=offset+.6:
            inventory.append(dict(**meta(name),offset=offset,available=False,**rates))
            continue
        d = frame(name,arr,offset)
        end = d['start']
        available = bool(last-end>=20.)
        inventory.append(dict(**meta(name),offset=offset,end=end,available=available,
                              timeLeft=last-end,**rates))
        short = cropped(arr,end,.6)
        history = cropped(arr,end)
        base = d['base']
        starts.append(pack(name,offset,end,'Old',base))
        for method,inputs in [('Fresh',short),('History',history)]:
            x = base.copy()
            x[:2] = vec2angles(vqf_direction(*inputs[:2],end))
            starts.append(pack(name,offset,end,method,x))
        if offset>0:
            w,stats = position_alignment(cropped(arr,end,3.),end,base)
            fit.append(dict(**meta(name),offset=offset,**stats))
            x = base.copy()
            x[:2] = w[:2]
            starts.append(pack(name,offset,end,'Tilt3',x))
            starts.append(pack(name,offset,end,'Full3',w))
    return inventory,starts,fit

if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'agent/codex/tilt_reset/vendor'))
    result = list(prev.each(sensor_starts,RECS))
    for i,key in enumerate(['inventory','starts','fits']):
        a = save([row for r in result for row in r[i]],key)
        print(key,len(a))
    (E/'inputs.sha256').write_text(''.join(digest(k)+'  '+k+'.csv\n' for k in ['inventory','starts','fits']),encoding='utf8')
    print(tab('inventory').query('offset==0').groupby('domain')[['accgap','gyrogap','radiogap']].max())
    print(tab('inventory').query('not available')[['name','offset','timeLeft']])
