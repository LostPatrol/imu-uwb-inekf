"""Post hoc transfer: changed mission direction, same library; controlled replay yaw offsets."""
import simulation as s
import recordings as r
from geometry import *
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


def file(name):
    d = g.load(name)
    return [dict(**v,delta=delta) for delta in (-.55,0.,.55) for v in r.replay(d,delta,True)]


def run(job):
    scene,action,mode = job
    frame = s.evaluate((scene,action,0,mode,96),offset=190000)
    M = frame[[f'e{i}' for i in range(12)]].to_numpy().reshape(-1,4)/np.sqrt(len(frame))
    return dict(scene=scene[0],act=action,method=['ESKF','InEKF'][mode],
                worst=trust(M[:,0],M[:,1:])[0],base=np.linalg.norm(M[:,0]))


if __name__=='__main__':
    tick = perf_counter()
    s.GOAL = 4*I[1]
    s.B,s.BASE,s.SHAPE = future(s.T,s.GOAL,Z,s.RMS)
    jobs,choices = [],[]
    for scene in s.scenes():
        if not scene[0].endswith('P0S1'):
            continue
        frame = pd.DataFrame(s.plan(scene)).set_index('act')
        sel = s.policies(frame)
        choices.append(dict(scene=scene[0],**sel))
        jobs.extend((scene,action,m) for m in (0,1) for action in sorted(set(sel.values())|{'r1t0','r0t2'}))
    names = sorted(p.stem for p in (g.UTIL/'csv-data').glob('const*/*.csv'))
    with ThreadPoolExecutor(4) as pool:
        alt = pd.DataFrame(pool.map(run,jobs))
        print('Y mission',perf_counter()-tick,flush=True)
        repeated = pd.DataFrame(sum(pool.map(file,names),[]))
    plans = pd.DataFrame(choices)
    print(plans.to_string(index=False))
    print(alt.groupby(['act','method']).worst.agg(['mean','size']))
    print(repeated.groupby(['delta','method']).err.agg(['mean','median']))
    plans.to_csv(OUT/'side_plan.csv',index=False)
    alt.to_csv(OUT/'side.csv',index=False)
    repeated.to_csv(OUT/'offset.csv',index=False,float_format='%.12g')
    print('seconds',perf_counter()-tick)
