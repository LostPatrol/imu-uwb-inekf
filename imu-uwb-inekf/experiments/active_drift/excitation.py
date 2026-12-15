"""Noncausal association check only. No synthetic rotation enters the features."""
from geometry import *
from scipy.stats import spearmanr
from concurrent.futures import ThreadPoolExecutor


def movement(name):
    d = g.load(name)
    omega = d.avg[60:560,3:]-d.history
    return dict(name=name,tilt_rate=np.sqrt(np.mean(np.sum(omega[:,:2]**2,axis=1))),
                spin=np.sqrt(np.mean(omega[:,2]**2)),layout=name[5],hand='manual' in name)


def report(frame):
    z = pd.read_csv(OUT/'offset.csv').pivot(index=['name','delta'],columns='method',values='err')
    for delta in (-.55,0.,.55):
        x = z.xs(delta,level=1)
        frame[str(delta)] = x.GG-x.EE
    z = z.drop(index=0.,level='delta')
    h = np.sqrt((z**2).groupby(level=0).mean())
    frame['both'] = h.GG-h.EE
    for key in ['-0.55','0.0','0.55','both']:
        for f in (frame,frame[~frame.hand]):
            print(key,len(f),spearmanr(f.tilt_rate,f[key]).statistic)
    print(frame.groupby('hand').tilt_rate.describe())
    frame.to_csv(OUT/'excitation.csv')


if __name__=='__main__':
    data = pd.read_csv(OUT/'real.csv')
    with ThreadPoolExecutor(4) as pool:
        f = pd.DataFrame(pool.map(movement,sorted(set(data.name)))).set_index('name')
    report(f)
