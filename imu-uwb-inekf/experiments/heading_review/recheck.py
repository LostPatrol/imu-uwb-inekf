"""Evaluate unmodified heading_scope interfaces. No estimator definitions here."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'heading_scope'))
import scope as s
from prune import commits, POLICIES
from signals import heading, wrap
E = HERE/'evidence'
E.mkdir(exist_ok=True)


def evaluate(case):
    key,sensors,init,gt = case
    chosen = s.setup(sensors,init)
    seed = s.prefix(sensors,init)
    diag = (seed[0],s.m.util.PHYSICAL[3:9,3:9].copy())
    rows = []
    def assess(method,path):
        out,_ = s.align(path,gt)
        yaw = np.abs(np.degrees(wrap(heading(out)-gt[:,3])))
        xy = np.linalg.norm(out[:,1:3]-gt[:,1:3],axis=1)
        good = (yaw<=15.)&(xy<=.20)
        early = (gt[:,0]>=.65)&(gt[:,0]<5.)
        assert early.sum()==87
        rows.append(dict(zip(s.ID,key),method=method,early=good[early].mean(),
                         at5=good[np.searchsorted(gt[:,0],5.)],wait=chosen[2],
                         **s.metrics(out,gt)))
    assess('DiagEE',s.track(sensors,(init,diag,False),mode='EE'))
    assess('PrefixEE',s.track(sensors,(init,seed,False),mode='EE'))
    assess('PrefixGG',s.track(sensors,(init,seed,False)))
    for phase in [0,30,60]:
        assess(f'EE{phase}',s.track(sensors,chosen,phase=phase,mode='EE'))
        if phase:
            assess(f'GG{phase}',s.track(sensors,chosen,phase=phase))
    assess('Single',s.track(sensors,chosen,count=1))
    # Same four streams, three previously implemented publication policies.
    pick,cond,wait = chosen
    tracks = np.stack([s.branch(sensors,pick,a,cond,np.pi/2/np.sqrt(12),s.BIAS,'GG',.2)
                       for a in s.FOUR])
    if wait:
        tracks = tracks[:,tracks[0,:,0]>=s.DECISION-1e-8]
    mixed = s.combine(tracks,'soft')
    assess('GG0',mixed)
    assess('Hard',s.combine(tracks,'hard'))
    assess('Commit5',commits(tracks,mixed,'Commit5',*POLICIES['Commit5'])[0])
    return rows


if __name__=='__main__':
    s.lock()
    t = time.perf_counter()
    stream = iter(s.cases())
    data = evaluate(next(stream))
    print('first window',time.perf_counter()-t,flush=True)
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=5) as pool:
        for i,group in enumerate(pool.map(evaluate,stream),2):
            data.extend(group)
            if i%16==0:
                print(i,round(time.perf_counter()-t,1),flush=True)
    table = pd.DataFrame(data).merge(s.roster()[s.ID+['dataset']],on=s.ID,validate='many_to_one')
    old = pd.read_csv(s.OUT/'results.csv')
    old = pd.concat([old,pd.read_csv(s.OUT/'prune.csv').query("method=='Commit5'")])
    for key,code in [('GG0','Four'),('EE0','EE4'),('GG30','Phase30'),('GG60','Phase60'),
                     ('Single','Single'),('Commit5','Commit5')]:
        a = table[table.method==key].merge(old[old.method==code],on=s.ID,validate='one_to_one')
        assert len(a)==192
        for col in ['joint','confirm','yaw','xy']:
            np.testing.assert_allclose(a[col+'_x'],a[col+'_y'],atol=1e-7)
    assert len(table)==192*12
    table.to_csv(E/'windows.csv',index=False,float_format='%.11g')
    print('matched six historical controls')
