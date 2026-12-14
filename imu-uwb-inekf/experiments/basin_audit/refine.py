"""Boundary and non-converged profile checks, plus finer local slope at the antipode."""
from extend import *

def solve_at(d,R,X,a,alt):
    u,v=alt[:2]
    delta=wrap(np.radians(a)-np.arctan2(u[0,1,0],u[0,0,0]))
    turns=delta*np.maximum(0.,1.-np.arange(len(u))*DT/2.)
    return solve(d,SO.from_euler('z',turns[:,None]).as_matrix()@u,v,N=140,tol=1e-8)

def repeat_one(d,R,X,alt,a,extra):
    r0=solve(d,spin(R,a),X,N=140,tol=1e-8)
    r1=solve_at(d,R,X,a,alt)
    results=[r0,r1]
    if extra:
        # Start again via a neighbor and keep the lower-cost outcome.
        for offset in (-7.5,7.5):
            init=solve(d,spin(R,a+offset),X,N=55)
            results.append(solve_at(d,R,X,a,init))
    best=min(results,key=lambda z:z[2]['cost'])
    return dict(**stats(d,*best,a),cost1=r0[2]['cost'],cost2=r1[2]['cost'],
                starts=len(results),dec1=r0[2]['dec'],dec2=r1[2]['dec'])

def runcheck(name,screen,pool):
    d=screening(name)[0] if screen else data(name)
    R,X=seed(d,20.)
    raw=pd.read_csv(E/('profile_extra.csv' if screen or name in HOLD else 'profile.csv'))
    x=raw[(raw.name==name)&(raw.sec==20)]
    b=x.loc[x.cost.idxmin()]
    alt=solve(d,spin(R,b.heading),X,False,N=120,tol=1.e-9)
    m=np.degrees(np.arctan2(alt[0][0,1,0],alt[0][0,0,0]))
    angles=[(m+a,'edge',a) for a in [-60,-30,30,60]]
    angles.extend([(np.degrees(d['yaw'][0])+180+a,'anti',a) for a in [-1,0,1]])
    angles.extend([(a,'retry',0) for a in x.loc[~x.converged,'seed']])
    def fn(v):
        a,tag,off=v
        return dict(**repeat_one(d,R,X,alt,a,tag=='retry'),screen=screen,tag=tag,offset=off)
    return list(pool.map(fn,angles))

if __name__=='__main__':
    t=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(5) as pool:
        for name in DEV+HOLD:
            is_bad=screening(name)[1]['removed']>0
            for sc in ([True,False] if name=='C2' else [is_bad]):
                y=runcheck(name,sc,pool)
                rows.extend(y)
                print(name,sc,sum(not v['converged'] for v in y),round(time.monotonic()-t,2),flush=True)
                save(rows,'refined')
