"""Supplementary internal controls after inspecting the primary results."""
from recheck import s, E, np, pd, ThreadPoolExecutor, threadpool_limits
from paired import episodes
from support_panel import arguments
from invariant import trace
from rig import ARMS


def score(case):
    key,sensors,init,gt = case
    mean,_ = s.prefix(sensors,init)
    rows = []
    for mode,spread in [('EE',26),('GG',26),('EE',45),('GG',45)]:
        paths = []
        for angle in s.FOUR:
            args = arguments(sensors,(init[0],mean,init[2]),angle,'Cell')
            args[6][9:12,9:12] = np.eye(3)*s.BIAS**2
            args[9] = .15**2
            if spread == 45:
                # Width sensitivity only. Rotate the world-vertical yaw mode to storage.
                X = args[5]
                u = np.zeros(15)
                u[:3] = X[2,:3]
                v = s.m.k.mapping(X)@u
                args[6] += ((np.pi/4)**2-(np.pi/2)**2/12)*np.outer(v,v)
            paths.append(trace(*args,*ARMS[mode],.2))
        out = s.align(s.combine(np.stack(paths),'soft'),gt)[0]
        rows.append(dict(zip(s.ID,('main',*key)),method=f'Cell{mode}{spread}',**s.metrics(out,gt)))
    return rows


if __name__=='__main__':
    s.lock()
    stream = iter(episodes('main'))
    data = score(next(stream))
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=5) as pool:
        for group in pool.map(score,stream):
            data.extend(group)
    t = pd.DataFrame(data).merge(s.roster()[s.ID+['dataset']],on=s.ID,validate='many_to_one')
    assert len(t)==143*4
    t.to_csv(E/'simple.csv',index=False,float_format='%.11g')
