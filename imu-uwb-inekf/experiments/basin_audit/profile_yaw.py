"""Joint all-state profile and independently seeded local optimizations. No truth prior."""
from smoother import *
from concurrent.futures import ThreadPoolExecutor

def stats(d,R,X,info,deg):
    theta=np.arctan2(R[0,1,0],R[0,0,0])
    n=len(X)
    c,H,g=lin(d,R,X,False)
    b=np.zeros(15*n)
    b[2]=1.
    variance=solveh_banded(H.T,b,lower=True,overwrite_ab=True,check_finite=False)[2]
    scale=np.sqrt(variance)
    err=np.degrees(wrap(np.arctan2(R[:,1,0],R[:,0,0])-d['yaw'][:n]))
    tr=np.linalg.norm(X[:,3:6]-d['pos'][:n],axis=1)
    return dict(name=d['name'],sec=(n-1)*DT,heading=np.degrees(theta),error=err[0],
        truth=np.degrees(d['yaw'][0]),seed=deg,**info,grad=g[0,2],GN=1./variance,
        score=g[0,2]*scale,cosine=g[0,2]*scale/np.sqrt(2*c),
        yaw_rms=np.sqrt(np.mean(err**2)),pos_rms=np.sqrt(np.mean(tr**2)),
        last=err[-1],bg=np.linalg.norm(X[0,6:9]),ba=np.linalg.norm(X[0,9:]),
        tilt=np.linalg.norm(SO.from_matrix(R[0]).as_euler('xyz')[:2]-d['base'][:2]),
        pshift=np.linalg.norm(X[0,3:6]-d['base'][6:9]),vshift=np.linalg.norm(X[0,:3]-d['base'][3:6]))

def fit_one(d,R0,X0,alt,a,tag):
    r1=solve(d,spin(R0,a),X0)
    u,v=alt[:2]
    # Alternative seed from a free minimum, warp its first two seconds to fix initial yaw.
    delta=wrap(np.radians(a)-np.arctan2(u[0,1,0],u[0,0,0]))
    turns=delta*np.maximum(0.,1.-np.arange(len(u))*DT/2.)
    r2=solve(d,SO.from_euler('z',turns[:,None]).as_matrix()@u,v)
    best=min([r1,r2],key=lambda k:k[2]['cost'])
    return dict(**stats(d,*best,a),tag=tag,cost1=r1[2]['cost'],cost2=r2[2]['cost'],
                dec1=r1[2]['dec'],dec2=r2[2]['dec'])

def study(d,sec,pool):
    R,X=seed(d,sec)
    a0=np.degrees(d['yaw'][0])
    alts=list(pool.map(lambda a:solve(d,spin(R,a),X,False,60),[0.,90.,180.,-90.]))
    free=[stats(d,*q,a) for a,q in zip([0,90,180,-90],alts)]
    best=min(alts,key=lambda k:k[2]['cost'])
    tasks=[(a,'circle') for a in range(-180,180,15)]
    offsets=[-5,0,5,150,170,175,180,185,190,210]
    tasks.extend([(a0+a,'local') for a in offsets])
    tasks.extend([(min(free,key=lambda v:v['cost'])['heading']+a,'minimum') for a in [-2,0,2]])
    fixed=list(pool.map(lambda z:fit_one(d,R,X,best,*z),tasks))
    for f,off in zip(fixed[24:],offsets+[-2,0,2]):
        f['offset']=off
    return fixed,free

if __name__=='__main__':
    t=time.monotonic()
    d=data('C1')
    R,X=seed(d,.5)
    print('warm',solve(d,R,X)[2],flush=True)
    rows,mins=[],[]
    with ThreadPoolExecutor(5) as pool:
        for name in DEV:
            d=data(name)
            for s in [.5,20.]:
                a,b=study(d,s,pool)
                rows.extend(a)
                mins.extend(b)
                x=min(a+b,key=lambda y:y['cost'])
                print(name,s,'err,cost,unconv,sec',round(x['error'],2),round(x['cost'],2),
                      sum(not u['converged'] for u in a),round(time.monotonic()-t,2),flush=True)
                save(rows,'profile')
                save(mins,'free')
