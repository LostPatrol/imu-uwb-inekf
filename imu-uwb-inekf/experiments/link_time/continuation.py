"""Keep running beyond 30 seconds without a reset. No record selected by outcome."""
from dataflow import JOBS, ARMS, OUT, CACHE, SimpleNamespace, load, read, run, np, pd, graph, truth
from records import prepare
from network import replay
from evaluate import metrics, label

METHODS = ['B','R','X']


def collect(i):
    job = JOBS[i]
    if isinstance(job,int):
        return []  # AAU already contains the next 30 seconds
    src = load(job)
    remaining = min(src.acc[-1,0],src.gyro[-1,0],src.r[-1,0],src.q[-1,0])-src.start
    meta = dict(source=src.source,name=src.name,unit=src.unit,protocol=label(src),duration=remaining)
    if remaining<60.:
        return [dict(meta,reason='short')]
    d = prepare(job[0],raw=src,seconds=60)
    args = {k:getattr(d,k) for k in ['imu','tilt','tag','lever','idx','diff','sigma','y']}
    signals = SimpleNamespace(**args,**graph(d.a,d.b,d.diff))
    k = np.arange(440,len(d.imu),5)
    ok,p,rot = truth(d,d.t[k])
    ref = SimpleNamespace(ok=ok,p=p[:,:2],yaw=rot.as_euler('ZYX')[:,0],k=k)
    keep = ok&(k>=2940)
    if not keep.any():
        return [dict(meta,reason='reference')]
    rows = []
    for arm in ARMS:
        base = replay(signals,'B',arm)
        for m in METHODS:
            if m=='X' and not d.diff:
                continue
            seq = base if m=='B' else replay(signals,m,arm)
            np.testing.assert_allclose(seq[:,:500],getattr(read(i,m),arm),atol=1.e-9,rtol=1.e-11)
            z = metrics(ref,base,seq)
            rec = dict(meta,arm=arm,method=m,reason='ok',n=keep.sum())
            for key in ['xy','fixed','h','xyproj']:
                rec['rms_'+key] = np.sqrt(np.mean(z[key][keep]**2))
            for key in ['bad','after','gain','J','spread','rescue','create']:
                rec[key] = z[key][keep].mean()
            rows.append(rec)
    return rows


if __name__=='__main__':
    table = pd.DataFrame([r for seq in run(collect,workers=4) for r in seq])
    table.to_csv(OUT/'continuation.csv',index=False,float_format='%.11g')
    print(table.drop_duplicates('name').groupby(['protocol','reason']).size())
