"""Characterize onset timing, output-only group translation and propagation cost."""
from stream import ARMS,OUT,read,np,pd,gap,norm,samples,run,perf_counter,follow,arguments
from trial import LIMIT
from finite import window
from decide import choose
from evaluate import gaps


def record(i):
    d,banks,ref,tr = (read(i,n) for n in ('input','bank','ref','trial'))
    times = samples(d)
    c = times*20-12
    idx = (c[:,None]+np.arange(20)).ravel()
    valid = ref.valid[idx]
    target = np.ascontiguousarray(ref.p[idx,:2])
    episodes,rows = [],[]
    for arm in ARMS:
        b = getattr(banks,arm)
        old = np.concatenate([choose(b,k) for k in c])
        hull = np.ascontiguousarray(b[:,idx,12:14].transpose(1,0,2))
        h = norm(gaps(hull,target))
        z = getattr(tr,arm+'_finite')
        alt = np.ascontiguousarray(z[:,10:30,12:14].reshape(-1,2))
        delta = gaps(hull,alt)
        score = (b[:,c,24]-b[:,c-10,24]).min(0)-z[:,10,24]
        on = score>LIMIT
        far = on&(norm(delta[::20])>.2)
        for name,sel in [('finite',on),('displaced',far)]:
            e = norm(old[:,12:14]-target)
            e1 = norm(old[:,12:14]+delta-target)
            e2 = norm(alt-target)
            a = np.repeat(sel,20)&valid
            ticks = np.arange(len(idx))
            for phase,period in [('first',ticks<500),('later',ticks>=500)]:
                if not period.any():
                    continue
                m = a&period
                rows.append(dict(arm=arm,phase=phase,source=d.source,unit=d.unit,record=i,mode=name,
                                 old=((e>.2)&m).sum(),translated=((e1>.2)&m).sum(),
                                 transfer=((e2>.2)&m).sum(),samples=m.sum()))
        # Maximal contiguous runs at 20 Hz. One missing truth sample breaks a run.
        for threshold in (.2,.5,1.):
            bad = valid&(h>threshold)
            starts = np.flatnonzero(bad&~np.r_[False,bad[:-1]])
            ends = np.flatnonzero(bad&~np.r_[bad[1:],False])+1
            for x,y in zip(starts,ends):
                if y-x<20:
                    continue
                u = np.flatnonzero(on)*20
                hits = u[(u>=x)&(u<y)]
                episodes.append(dict(arm=arm,record=i,name=d.name,unit=d.unit,source=d.source,
                                     threshold=threshold,start=5.+x/20,duration=(y-x)/20,peak=max(h[x:y]),
                                     advance=int(((u>=x-20)&(u<x)).any()),detected=int(len(hits)>0),
                                     delay=(hits[0]-x)/20 if len(hits) else np.nan,
                                     touched=int(np.repeat(on,20)[x:y].any()),
                                     recovered=int((np.repeat(on,20)[x:y]&(e2[x:y]<=threshold)).sum())))
    return episodes,rows


def bench():
    # Exclude JIT, disk reads and the original bank. Include candidate validation.
    rows = []
    done = set()
    for i in range(143):
        d = read(i)
        if d.source in done:
            continue
        done.add(d.source)
        args = arguments(d,'R')
        for t in [5,*samples(d)]:
            k = t*100-110
            begin = perf_counter()
            w = window(d,k)
            mid = perf_counter()
            follow(d,args,'GG',k,k+50,*w['finite'])
            rows.append(dict(source=d.source,t=t,fit=(mid-begin)*1.e3,
                             total=(perf_counter()-begin)*1.e3))
    df = pd.DataFrame(rows)
    return df[~df.duplicated(['source','t'],keep='last')]


if __name__=='__main__':
    pairs = run(record)
    for j,name in enumerate(['episodes','translation']):
        df = pd.DataFrame([r for pair in pairs for r in pair[j]])
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    bench().to_csv(OUT/'cost.csv',index=False,float_format='%.10g')
