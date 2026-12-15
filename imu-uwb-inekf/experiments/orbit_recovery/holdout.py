"""Independent comparator. Preselect the old online winner before seeing validation packets."""
from stream import ARMS,OUT,CACHE,np,pd,read,samples,run,arguments,follow


def control(i):
    d,banks = read(i),read(i,'bank')
    args = arguments(d,'R')
    saved = {}
    for arm in ARMS:
        b = getattr(banks,arm)
        rows = []
        for t in samples(d):
            k = 100*t-110
            paths = b[:,k//5]
            old = paths[paths[:,24].argmin()]
            rows.append(follow(d,args,arm,k,k+150,old[:9].reshape(3,3),old[9:24]))
        saved[arm+'_refresh'] = np.stack(rows)
    np.savez(CACHE/f'refresh_{i}.npz',**saved)
    return d.name


if __name__=='__main__':
    run(control)
