"""Exact radial marginalization for G. Compare sphere integration and Cartesian GH."""
from trial import *
from law import direct
from probe import snapshots
from scipy.special import roots_hermitenorm

def radial(P,W,g,n):
    # Signed Maxwell radius has density r^2 times a standard normal.
    u,w=np.polynomial.legendre.leggauss(n)
    v=np.pi*np.arange(2*n)/n
    t=np.sqrt(1-u*u)
    N=np.column_stack([np.outer(t,np.cos(v)).ravel(),np.outer(t,np.sin(v)).ravel(),np.repeat(u,len(v))])
    wt=np.repeat(w/(2*len(v)),len(v))
    C=np.linalg.cholesky(P[:3,:3])
    T=np.linalg.solve(C,P[:3,:]).T
    R=P-T@T.T
    tn=N@T.T
    b=tn@W.T
    p=N@C.T
    k=np.linalg.norm(p,axis=1)
    h=p/k[:,None]
    a=(h@g)[:,None]*h
    c=g-a
    d=np.cross(g,h)
    x=k*k
    e=np.exp(-x/2)
    f=np.exp(-2*x)
    mu=((d*b).sum(axis=1)*(1-(1-x)*e)/k)@wt
    bar=a+e[:,None]*c
    tilt=3*a+((3-x)*e)[:,None]*c
    cross=R@W.T@(wt@bar)+(wt*(tilt*b).sum(axis=1))@tn
    S=W@R@W.T
    def q(v,A,j,s,t):
        return (j*((a@v)*a).sum(axis=1)+2*A*((a@v)*c).sum(axis=1)
                +s*((c@v)*c).sum(axis=1)+t*((d@v)*d).sum(axis=1))
    v0=q(S,e,1,(1-f)/(2*x),(1.5-2*e+.5*f)/x)
    ba,bc,bd=[(b*z).sum(axis=1) for z in (a,c,d)]
    v1=(3*ba**2+2*(3-x)*e*ba*bc+(1-(1-4*x)*f)*bc**2/(2*x)
        +(1.5-2*(1-x)*e+.5*(1-4*x)*f)*bd**2/x)
    return mu,(v0+v1)@wt-mu*mu,cross

def reference(P,W,g,n):
    orders=[roots_hermitenorm(m) for m in [n,n,53]]
    pts,ws=zip(*orders)
    p=np.array(np.meshgrid(*pts,indexing='ij')).reshape(3,-1).T
    wt=np.array(np.meshgrid(*ws,indexing='ij')).reshape(3,-1).prod(axis=0)
    # Direct's helper is undefined at exactly zero, which is the identity.
    p[np.linalg.norm(p,axis=1)==0,0]=1.e-12
    return direct(P,W,g,p,wt/wt.sum())

if __name__=='__main__':
    rows=[]
    for name in OLD+EXTRA:
        d=data(name)
        for ang in [None,180]:
            ss=snapshots(*initial(d,ang),*(d[k] for k in ['U','Y','idx','A','l','r']))
            for row in ss:
                i,m=row[:2].astype(int)
                R,x,P=row[2:11].reshape(3,3),row[11:23],row[23:].reshape(15,15)
                a,b,W=project(R,x,d['Y'][m],d['A'],d['l'],(i+1)*DT,3)
                g=b/np.linalg.norm(b)-a/np.linalg.norm(a)
                mu,v,u=radial(P,W,g,24)
                def err(r):
                    return max(abs(mu-r[0]),abs(v-r[1]),abs(u-r[2]).max())
                rows.append(dict(name=name,angle=ang or 'natural',packet=m,quad12=err(radial(P,W,g,12)),
                                 gh=err(reference(P,W,g,6)),yaw=err(yaw_stats(P,W,g))))
    df=pd.DataFrame(rows)
    print(df.iloc[:,3:].describe())
    df.to_csv(OUT/'radial.csv',index=False)
