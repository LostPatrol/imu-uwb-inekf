"""Freeze original inputs and independent reference samples. Time index zero is 0.6 s."""
import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'common_action'))
from bank import JOBS, ARMS, load, aau, np, pd, run, njit, truth
from score import gap, norm
from transport import P0, Q, radio, retract, propagate
sys.path.insert(0,str(HERE))
OUT = HERE/'evidence'
CACHE = HERE.parents[2]/'agent/codex/link_time/cache'


def read(i,typ='input'):
    with np.load(CACHE/f'{typ}_{i}.npz',allow_pickle=False) as f:
        return SimpleNamespace(**{k:v if v.ndim else v.item() for k,v in f.items()})


def graph(aa,bb,diff):
    # Coordinates are labels only. Dormant, independent columns have no effect.
    nodes,ab = np.unique(np.r_[aa,bb],axis=0,return_inverse=True)
    a,b = ab.reshape(2,-1)
    if diff:
        assert (a!=b).all()
    else:
        b = a.copy()
    edges,pair = np.unique(np.sort(np.c_[a,b],axis=1),axis=0,return_inverse=True)
    return dict(nodes=nodes,a=a,b=b,pair=pair.reshape(-1),edges=edges)


def prepare(i):
    job = JOBS[i]
    d = aau(job) if isinstance(job,int) else load(job)
    take = ['imu','tilt','tag','idx','lever','diff','sigma','y','source','unit','name','site']
    np.savez(CACHE/f'input_{i}.npz',**{k:getattr(d,k) for k in take},**graph(d.a,d.b,d.diff))
    k = np.arange(440,len(d.imu),5)
    ok,p,R = truth(d,d.t[k])
    np.savez(CACHE/f'ref_{i}.npz',ok=ok,p=p[:,:2],yaw=R.as_euler('ZYX')[:,0],k=k)
    return d.name


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    run(prepare)
