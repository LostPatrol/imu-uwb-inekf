"""One-step forecasts on an identical innovation stream. Winner chosen before the packet."""
from dataflow import ARMS, OUT, read, run, njit, np, pd
from network import identifiers, forecast, update
from bank import read as snapshot
from evaluate import label


@njit(cache=True,nogil=True)
def prequential(tape,idx,ids,white):
    hist = np.zeros((len(tape),1+ids.max(),2))
    score = np.zeros(len(tape))
    previous = 0
    out = np.empty((len(idx),10))
    for j,k in enumerate(idx):
        if k!=previous:
            hist *= np.exp(-.01*(k-previous))
            previous = k
        a,b,e = ids[j]
        best = score.argmin()
        for m in range(len(tape)):
            r,var = tape[m,j]
            z2 = r*r/var
            loss = .5*np.log(var)+2.*np.log1p(.25*z2)
            if m==best:
                out[j,0] = 4.*z2/(4.+z2)-1.
                out[j,1] = loss
                for method in range(1,5):
                    logvar = forecast(hist[m],a,b,e,method)
                    v = var+white*np.expm1(logvar)
                    out[j,1+method] = logvar
                    out[j,5+method] = .5*np.log(v)+2.*np.log1p(.25*r*r/v)-loss
            update(hist[m],a,b,e,z2)
            score[m] += loss
    return out


def collect(i):
    d = read(i)
    bank = snapshot(i)
    assert d.name==bank.name and np.array_equal(d.idx,bank.idx)
    ids = identifiers(d)
    rows = []
    for arm in ARMS:
        stream = prequential(getattr(bank,arm+'innov'),d.idx,ids,d.sigma**2)
        for start,end in [(5,30),(30,60)]:
            take = (d.idx>=100*start-60)&(d.idx<100*end-60)
            if take.any():
                x = stream[take]
                y = x[:,0]
                # Normal equations for incremental out-of-source prediction.
                D = np.column_stack([np.ones(len(y)),x[:,2],x[:,3],x[:,5],y])
                M = D.T@D/len(y)
                row = dict(source=d.source,protocol=label(d),name=d.name,unit=d.unit,arm=arm,
                           start=start,n=len(x),loss=x[:,1].mean())
                row.update({'M'+str(l)+str(j):M[l,j] for l in range(5) for j in range(5)})
                row.update({m:s for m,s in zip('URHX',x[:,6:].mean(axis=0))})
                rows.append(row)
    return rows


def summarize():
    v = pd.read_csv(OUT/'forecasts.csv')
    z = v.groupby(['arm','start','source','protocol','unit']).mean(numeric_only=True)
    agg = z.groupby(['arm','start','source','protocol']).mean()
    risk = []
    for (arm,start,source,protocol),r in agg.iterrows():
        def matrix(row):
            return np.array([[row['M'+str(i)+str(j)] for j in range(5)] for i in range(5)])
        train = z.reset_index().query('start==5 and arm==@arm and source!=@source')
        A = matrix(train.groupby('source').mean(numeric_only=True).mean())
        B = matrix(r)
        result = dict(arm=arm,start=start,source=source,protocol=protocol,**{k:r[k] for k in 'URHX'})
        for p in (3,4):
            # Predict the next bounded scale score with intercept, global, own
            # edge, then add the feature excluding all own-edge measurements.
            w = np.linalg.lstsq(A[:p,:p],A[:p,4],rcond=1.e-9)[0]
            vec = np.r_[w,np.zeros(4-p),-1.]
            result['mse'+str(p)] = vec@B@vec
        result['coefficient'] = w[-1]
        result['reduction'] = 1.-result['mse4']/result['mse3']
        risk.append(result)
    df = pd.DataFrame(risk)
    df.to_csv(OUT/'predictive.csv',index=False,float_format='%.11g')
    print(df.query('start==5').round(6).to_string(index=False))


if __name__=='__main__':
    import sys
    if '--raw' in sys.argv:
        df = pd.DataFrame([r for seq in run(collect,workers=3) for r in seq])
        df.to_csv(OUT/'forecasts.csv',index=False,float_format='%.14g')
    summarize()
