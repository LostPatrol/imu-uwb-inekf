"""Launch candidate filters, score their first half second, cache a second of output."""
from stream import CACHE,ARMS,np,run,read,arguments,samples,follow
from finite import window,variants

MODES = ('finite','local','fixed','line')
LIMIT = np.log(20.*60.)


def trial(i):
    d,banks = read(i),read(i,'bank')
    a = arguments(d,'R')
    times = samples(d)
    info = np.full((len(times),3),np.nan)
    paths = {arm+'_'+name:np.full((len(times),31,26),np.nan) for name in MODES for arm in ARMS}
    for j,t in enumerate(times):
        k = 100*t-110
        w = window(d,k)
        if w is None:
            continue
        info[j] = w['amp'],w['loss'],len(w['F'])
        for arm in ARMS:
            parent = getattr(banks,arm)[:,k//5]
            seeds = variants(w,parent[parent[:,24].argmin()],d.lever)
            for name in MODES:
                z = follow(d,a,arm,k,k+150,*seeds[name])
                assert np.isfinite(z).all()
                paths[arm+'_'+name][j] = z
    np.savez(CACHE/f'trial_{i}.npz',info=info,**paths)
    return d.name


if __name__=='__main__':
    run(trial)
