"""Additional nulls. Does merely resetting uncertainty and history explain the predictive gain?"""
from stream import ARMS,OUT,np,pd,read,arguments,follow,samples,run
from trial import LIMIT


def controls(i):
    d,banks,tr = read(i),read(i,'bank'),read(i,'trial')
    args = arguments(d,'R')
    rows = []
    for arm in ARMS:
        b = getattr(banks,arm)
        for j,t in enumerate(samples(d)):
            k = 100*t-110
            a = k//5
            z = getattr(tr,arm+'_finite')[j]
            score = (b[:,a+10,24]-b[:,a,24]).min()-z[10,24]
            if not score>LIMIT:
                continue
            matched = []
            for old in b[:,a]:
                for zero in (False,True):
                    x = old[9:24].copy()
                    if zero:
                        x[6:] = 0.
                    m = follow(d,args,arm,k,k+50,old[:9].reshape(3,3),x)
                    matched.append(m[-1,24]-z[10,24])
            # Null also includes the same fit and nonlinear solve seeded at the old winner.
            local = getattr(tr,arm+'_local')[j,10,24]-z[10,24]
            rows.append(dict(record=i,t=t,arm=arm,score=score,history=min(matched[::2]),
                             zero=min(matched[1::2]),local=local))
    return rows


if __name__=='__main__':
    rows = [r for batch in run(controls) for r in batch]
    pd.DataFrame(rows).to_csv(OUT/'restart.csv',index=False,float_format='%.12g')
