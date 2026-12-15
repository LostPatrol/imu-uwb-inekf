"""Counterfactual crossover. Keep recipient states but import donor log weights causally."""
from dataflow import np, read, ARMS, run, CACHE, OUT, pd
from network import track, arguments, P0, Q, initial
from evaluate import label


def collect(i):
    d = read(i)
    params = arguments(d,'R')[:-1]
    weights = {}
    stored = read(i,'R')
    for arm in ARMS:
        weights[arm] = np.empty((4,len(d.y)))
        for j in range(4):
            fit = track(*initial(d,j),P0,Q,int(arm=='GG'),*params,2,None,weights[arm][j])
            np.testing.assert_allclose(fit,getattr(stored,arm)[j],rtol=1.e-10,atol=1.e-10)
    outputs = {}
    for arm,donor in [('GG','EE'),('EE','GG')]:
        outputs[arm] = np.stack([track(*initial(d,j),P0,Q,int(arm=='GG'),*params,-1,None,weights[donor][j])
                                 for j in range(4)])
    np.savez(CACHE/f'swap_{i}.npz',**outputs)
    mask = (d.idx>=440)&(d.idx<2940)
    g,e = [weights[m][:,mask].reshape(-1) for m in ARMS]
    return dict(unit=d.unit,name=d.name,source=d.source,protocol=label(d),n=len(g),
                median=np.median(abs(g-e)),p95=np.quantile(abs(g-e),.95),corr=np.corrcoef(g,e)[0,1])


if __name__=='__main__':
    df = pd.DataFrame(run(collect))
    df.to_csv(OUT/'exchange.csv',index=False,float_format='%.11g')
