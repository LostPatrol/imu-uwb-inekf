"""Differentiate the real posterior-to-posterior map along recorded decisions, not virtual faults."""
from concurrent.futures import ThreadPoolExecutor
from scene import np,pd,OUT,read,norm,ARMS
from stream import arguments,track,initial,P0,Q


def test(r):
    d,banks = read(r.record),read(r.record,'bank')
    args = arguments(d,'R')
    k = r.t*100-60
    end = k+95
    m = np.searchsorted(d.idx,end,side='right')
    pars = (d.imu[:end],d.lever,d.idx[:m],args[3][:m],args[4][:m],d.diff,
            d.y[:m],args[7][:m],*args[8:11],args[11][:m],args[12])
    u = np.array([r.dx,r.dy])/r.length
    rows = []
    for arm in ARMS:
        b = getattr(banks,arm)
        j = b[:,end//5,24].argmin()
        def value(step):
            x = np.empty((end//5+1,26))
            track(*initial(d,j),P0,Q,int(arm=='GG'),*pars,None,None,x,np.r_[k,step*u])
            return x[k//5+np.array([0,5,10,15,19]),12:14]
        for eps in [.001,.0005]:
            sec = ((value(eps)-value(-eps))@u)/(2.*eps)
            assert abs(sec[0]-1.)<1.e-7
            rows.append(dict(record=r.record,unit=d.unit,t=r.t,arm=arm,eps=eps,
                             q25=sec[1],q50=sec[2],q75=sec[3],q95=sec[4]))
    return rows


if __name__=='__main__':
    data = pd.read_csv(OUT/'alerts.csv')
    events = list(data.query("arm=='GG' and mode=='info_gate'").itertuples())
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = [test(events[0]),*list(pool.map(test,events[1:]))]
    pd.DataFrame([v for b in blocks for v in b]).to_csv(OUT/'derivative.csv',index=False,float_format='%.11g')
