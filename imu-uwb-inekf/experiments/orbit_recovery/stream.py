"""Read the same continuous recordings as link_time and freeze untouched R banks."""
from pathlib import Path
import sys
from types import SimpleNamespace
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'link_time'))
from dataflow import ARMS,JOBS,load,aau,graph,np,pd,run,njit,truth,P0,Q,gap,norm
from records import prepare
from network import track,initial,arguments
from replay import rotation
sys.path.insert(0,str(HERE))
OUT = HERE/'evidence'
CACHE = HERE.parents[2]/'agent/codex/orbit_recovery/cache'


def read(i,prefix='input'):
    with np.load(CACHE/f'{prefix}_{i}.npz',allow_pickle=False) as a:
        return SimpleNamespace(**{k:v if v.ndim else v.item() for k,v in a.items()})


def samples(d):
    return np.arange(5,(len(d.imu)+60)//100)


def make(i):
    job = JOBS[i]
    if isinstance(job,int):
        src = aau(job)
    else:
        src = load(job)
        end = min(src.acc[-1,0],src.gyro[-1,0],src.r[-1,0],src.q[-1,0])-src.start
        if end>=60.:
            src = prepare(job[0],raw=src,seconds=60)
    keys = ['name','unit','site','source','imu','tag','tilt','idx','y','sigma','diff','lever']
    d = SimpleNamespace(**{k:getattr(src,k) for k in keys},**graph(src.a,src.b,src.diff))
    np.savez(CACHE/f'input_{i}.npz',**vars(d))
    return src,d


def baseline(i):
    src,d = make(i)
    args = arguments(d,'R')
    banks = {}
    for arm in ARMS:
        z = np.empty((4,1+len(d.imu)//5,26))
        for j in range(4):
            h = track(*initial(d,j),P0,Q,int(arm=='GG'),*args,None,None,z[j])
            np.testing.assert_allclose(h[:,:3],z[j,88:-1,12:15],rtol=0,atol=1.e-10)
            np.testing.assert_array_equal(h[:,4],z[j,88:-1,24])
        assert np.isfinite(z).all()
        banks[arm] = z
    np.savez(CACHE/f'bank_{i}.npz',**banks)
    ok,p,R = truth(src,src.t[::5])
    np.savez(CACHE/f'ref_{i}.npz',valid=ok,p=p,yaw=R.as_euler('ZYX')[:,0],R=R.as_matrix())
    return d.name


def follow(d,args,arm,k,end,R,x,prior=P0):
    # Use packets (k,end]. The initialization has already used the packet at k.
    part = slice(*np.searchsorted(d.idx,[k,end],side='right'))
    par = (d.imu[k:end],d.lever,d.idx[part]-k,args[3][part],args[4][part],d.diff,
           d.y[part],args[7][part],*args[8:11],args[11][part],args[12])
    out = np.empty((1+(end-k)//5,26))
    track(R.copy(),x.copy(),prior,Q,int(arm=='GG'),*par,None,None,out)
    return out


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    run(baseline)
