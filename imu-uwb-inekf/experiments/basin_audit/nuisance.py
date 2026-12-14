"""Retrospective offline-only sensitivity to nuisance regularization."""
from refine import *
def sensitivity(name,pool):
    d,meta=screening(name)
    d['prior_scale']=10.
    R,X=seed(d,20.)
    alts=list(pool.map(lambda a:solve(d,spin(R,a),X,False,65),[0.,90.,180.,-90.]))
    free=[stats(d,*q,a) for a,q in zip([0,90,180,-90],alts)]
    b=min(free,key=lambda q:q['cost'])
    best=min(alts,key=lambda q:q[2]['cost'])
    angles=[b['heading']+a for a in [-60,60]]+[b['truth']+180]
    vals=list(pool.map(lambda a:fit_one(d,R,X,best,a,'weak'),angles))
    return dict(name=name,screen=meta['removed']>0,error=b['error'],pos=b['pos_rms'],yaw=b['yaw_rms'],
         span=np.ptp([u['cost'] for u in free]),edge=min(v['cost'] for v in vals[:2])-b['cost'],
         anti=vals[2]['cost']-b['cost'],free_ok=sum(u['converged'] for u in free),
         edge_ok=sum(v['converged'] for v in vals))

if __name__=='__main__':
    rows=[]
    t=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for name in DEV+HOLD:
            rows.append(sensitivity(name,pool))
            print(name,round(time.monotonic()-t,1),flush=True)
            save(rows,'nuisance')
