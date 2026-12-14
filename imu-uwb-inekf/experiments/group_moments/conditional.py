"""Post hoc matched test of a standard 1-D Gaussian quadrature with conditional linear regression."""
from trial import *
from scipy.special import roots_hermitenorm

@njit(cache=True)
def approx(P,W,g,z,weights):
    s=np.sqrt(P[2,2])
    h=P[:,2].copy()/s
    B=P@W.T
    b=W@h
    S=W@B-np.outer(b,b)
    mu=var=mx=0.
    av=np.zeros(3)
    for i in range(len(z)):
        t=s*z[i]
        A=1. if t==0. else np.sin(t)/t
        C=0. if t==0. else 2*np.sin(.5*t)**2/t
        a=np.array([A*g[0]+C*g[1],A*g[1]-C*g[0],g[2]])
        v=z[i]*(a@b)
        mu+=weights[i]*v
        av+=weights[i]*a
        mx+=weights[i]*v*z[i]
        var+=weights[i]*(a@S@a+v*v)
    return mu,var-mu*mu,B@av+h*(mx-av@b)

@njit(cache=True,nogil=True)
def control(R,x,P,U,Y,idx,A,l,r,z,weights):
    state=np.full((len(U)+1,21),np.nan)
    state[0,:9]=R.flatten()
    state[0,9:]=x
    reject=0
    for i in range(len(U)):
        R,x,F=predict(R,x,U[i])
        P=F@P@F.T+Q
        for j in range(idx[i],idx[i+1]):
            y=Y[j]
            t=(i+1)*DT
            f,H=observation(R,x,y,A,l,t)
            _,_,W=project(R,x,y,A,l,t,3)
            m,v,u=approx(P,W,H[6:9].copy(),z,weights)
            f+=m
            nis=f*f/(v+r)
            if nis>25:
                reject+=1
                continue
            den=v+r*max(1.,np.sqrt(nis)/2)
            R,x,G=retract(R,x,-u*(f/den),1,1)
            P=G@(P-np.outer(u,u)/den)@G.T
            P=.5*(P+P.T)
        if not np.isfinite(P).all() or not np.isfinite(x).all() or np.linalg.norm(x[3:6])>1.e3:
            break
        state[i+1,:9]=R.flatten()
        state[i+1,9:]=x
    return state,reject

def check(name):
    d=data(name)
    rows=[]
    for n in [5,9]:
        z,w=roots_hermitenorm(n)
        for a in [None]+list(range(-150,181,30)):
            tic=time.perf_counter()
            s,c=control(*initial(d,a),*(d[k] for k in ['U','Y','idx','A','l','r']),z,w/w.sum())
            rows.append(dict(name=name,angle=a if a is not None else 'natural',arm='C'+str(n),
                             reject=c,seconds=time.perf_counter()-tic,**assess(d,s)))
    print(name,round(time.monotonic()-start,1),flush=True)
    return rows

if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        df=pd.DataFrame(sum(pool.map(check,EXTRA+OLD),[]))
    df.to_csv(OUT/'conditional.csv',index=False,float_format='%.12g')
    print(df.groupby([df.angle=='natural','arm']).capture.mean())
