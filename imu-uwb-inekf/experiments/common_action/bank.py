"""Record the frozen Cauchy banks. The reference is kept separate from sensor replay."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'radio_ambiguity'))
from controls import aau, files, load, np, pd, truth, estimate
from audit import trajectory, rotation, njit
from types import SimpleNamespace
sys.path.insert(0, str(HERE))  # legacy imports prepend sibling experiment folders

OUT = HERE/'evidence'
CACHE = HERE.parents[2]/'agent/codex/common_action/cache'
JOBS = [*files(), *range(2, 13)]
ARMS = ('GG', 'EE')


def build(i):
    job = JOBS[i]
    d = aau(job) if isinstance(job, int) else load(job)
    data = {k:getattr(d, k) for k in ('name','unit','source','site','imu','lever','idx',
                                       'y','a','b','diff','sigma')}
    t = np.arange(5, 60 if isinstance(job,int) else 30)
    k = t*100-60
    np.testing.assert_allclose(d.t[k]-d.start, t, atol=1.e-6)
    for arm in ARMS:
        tape = np.empty((4, len(d.y), 3))
        paths, snaps = estimate(d, arm, decay=3, tape=tape)
        data[arm] = snaps[:,t]
        data[arm+'yaw'] = paths[:,k,3]
        data[arm+'win'] = paths[:,k,4].argmin(axis=0)
        data[arm+'innov'] = tape[:,:,:2]
    np.savez(CACHE/f'bank{i}.npz', t=t, **data)
    valid, p, rot = truth(d,d.t)
    np.savez(CACHE/f'ref{i}.npz', valid=valid[k], p=p[k,:2], yaw=rot.as_euler('ZYX')[k,0])
    return d.name


def read(i, prefix='bank'):
    with np.load(CACHE/f'{prefix}{i}.npz',allow_pickle=False) as f:
        return SimpleNamespace(**{k:v if v.ndim else v.item() for k,v in f.items()})


def run(func, workers=5):
    start = perf_counter()
    rows = [func(0)]
    print(1, round(perf_counter()-start,1),flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(func, range(1,len(JOBS))),2):
            rows.append(result)
            if i%20==0 or i==len(JOBS):
                print(i, round(perf_counter()-start,1),flush=True)
    return rows


if __name__ == '__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    run(build)
