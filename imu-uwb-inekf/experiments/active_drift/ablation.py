"""Post hoc: independent seeds, separate mean vs reset; cross cells are diagnostic."""
from simulation import *


def one(args):
    scene,action,m,r = args
    data = evaluate((scene,action,0,m,96),offset=190000,reset=r)
    M = data[[f'e{i}' for i in range(12)]].to_numpy().reshape(-1,4)/np.sqrt(len(data))
    return dict(scene=scene[0],act=action,code='EG'[m]+'EG'[r],
                worst=trust(M[:,0],M[:,1:])[0],base=np.linalg.norm(M[:,0]),
                p5=np.sqrt(np.mean(data.p5**2)),angle=data.angle.median())


if __name__=='__main__':
    jobs = [(scene,action,m,r) for scene in scenes() if scene[0].endswith('P0S1')
            for action in ['idle','r0t0','r1t0','r1t2'] for m in (0,1) for r in (0,1)]
    tick = perf_counter()
    with ThreadPoolExecutor(4) as pool:
        df = pd.DataFrame(pool.map(one,jobs))
    print(perf_counter()-tick)
    df.to_csv(OUT/'ablation.csv',index=False)
    print(df.groupby(['act','code']).mean(numeric_only=True).round(4))
