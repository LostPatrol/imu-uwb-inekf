"""Supplementary controlled 2x2 prior intervention on a fixed flight action."""
from flight import *


def evaluate_cell(job):
    scene,yaw,gz,action,mode,later = job
    name,anc,p0,sd = scene
    sd = sd.copy()
    sd[2],sd[11] = yaw,gz
    # Same random draws for all prior cells, both methods and both alternatives.
    scene = (name,anc,p0,sd)
    data = monte((scene,action,dict(family())[action],mode,later,96))
    return data.assign(yaw=yaw,gz=gz)


def summary(df):
    w = df.groupby(['scene','yaw','gz','act','method']).err.apply(lambda x:np.sqrt(np.mean(x*x))).unstack()
    e = w.xs('p1d3',level='act')-w.xs('hover',level='act')
    e['interaction'] = e.InEKF-e.ESKF
    print(e.round(4))
    print(e.groupby(['yaw','gz']).mean().round(4))
    e.to_csv(OUT/'factor_effect.csv')


if __name__=='__main__':
    tick = perf_counter()
    later,H = mission()
    jobs = [(scene,yaw,gz,act,m,later) for scene in scenes() if scene[0].endswith('P0S1')
            for yaw in (.12,.55) for gz in (.008,.025) for act in ['p1d3','hover'] for m in [0,1]]
    with ThreadPoolExecutor(5) as pool:
        df = pd.concat(pool.map(evaluate_cell,jobs),ignore_index=True)
    df.to_csv(OUT/'factor.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    summary(df)
    print('elapsed',perf_counter()-tick)
