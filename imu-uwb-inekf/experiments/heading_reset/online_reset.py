"""Exploratory transfer to the previous online trigger, unchanged from RECOVER."""
from roster import blocks, reduced
from recovery_study import (data, replay, np, row, lock, collect, score, unseen_units, pd, PREVIOUS)


def timed(r):
    s,x,sd,gt = data(r)
    out = []
    for length,k in [(10,1),(6,0),(0,-1)]:
        sensors = s if not length else reduced(s,length,k)
        for method in ['Recover','Adaptive']:
            path,bank = replay(r,sensors,x,sd,method)
            result = score(r,path,bank,gt,8.+length) if length else score(r,path,bank,gt,5.,25.)
            out.append(dict(**row(r),method=method,length=length,links=k,**result))
    return out


def check(r):
    s,x,sd,gt = data(r)
    rows = []
    for length,k in [(3,0),(6,1),(12,1),(12,2)]:
        path,bank = replay(r,reduced(s,length,k),x,sd,'Recover')
        result = score(r,path,bank,gt,8.+length)
        rows.append(dict(**row(r),method='Recover',length=length,links=k,**result))
    return rows


if __name__=='__main__':
    lock()
    old = pd.read_csv(PREVIOUS/'replication.csv').query("method=='Recover'")
    control = collect(unseen_units(),check,'trigger_check',workers=5)
    joined = control.merge(old,on=['file','length','links'],validate='one_to_one')
    assert len(joined)==64
    for k in ['joint','xy','yaw_ok']:
        np.testing.assert_allclose(joined[k+'_x'],joined[k+'_y'],atol=1.e-7)
    print('Previous online trigger reproduced.')
    d = collect(blocks(),timed,'online')
    print(d.groupby(['method','length'])[['joint','xy','yaw','joint95']].mean().round(5))
