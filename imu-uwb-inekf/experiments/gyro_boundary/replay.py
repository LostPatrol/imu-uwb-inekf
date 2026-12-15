"""Matched physical-tangent replay. TG includes a virtual velocity bias."""
from panel import *
from numba import njit
from concurrent.futures import ThreadPoolExecutor
import time

@njit(cache=True)
def cross(x):
    return np.array([[0.,-x[2],x[1]],[x[2],0.,-x[0]],[-x[1],x[0],0.]])

@njit(cache=True)
def rotation(x):
    t=np.sqrt(x@x)
    A=cross(x); B=A@A
    s,c,d=1.-t*t/6,.5-t*t/24,1./6-t*t/120
    if t>1.e-4:
        s,c,d=np.sin(t)/t,(1-np.cos(t))/(t*t),(t-np.sin(t))/t**3
    return I+s*A+c*B,I+c*A+d*B

@njit(cache=True)
def propagate(R,x,u):
    # x = (v,p,bg,ba,bnu), physical errors = world rot, v,p, body biases.
    w=dt*(u[3:]-x[6:9])
    A,J=rotation(w)
    C,L=rotation(.5*w)
    mid=R@C
    f=mid@(u[:3]-x[9:12])
    nv=-mid@x[12:]
    F=np.eye(18)
    F[:3,9:12]=-dt*R@J
    K=-.5*dt*R@L
    V=-dt*cross(f)
    F[3:6,:3]=V
    F[3:6,9:12]=V@K
    F[3:6,12:15]=-dt*mid
    F[6:9,:]=.5*dt*F[3:6,:]
    F[6:9,3:6]=dt*I
    F[6:9,6:9]=I
    F[6:9,15:]=-dt*mid
    F[6:9,:3]-=dt*cross(nv)
    F[6:9,9:12]-=dt*cross(nv)@K
    y=x.copy()
    y[3:6]+=dt*(x[:3]+nv)+.5*dt**2*(f+G)
    y[:3]+=dt*(f+G)
    return R@A,y,F

@njit(cache=True)
def algebra(y,tg):
    M=np.zeros((9,9))
    for k in range(0,9,3):
        M[k:k+3,k:k+3]=cross(y[:3])
        if k>0 and tg:
            M[k:k+3,:3]=cross(y[k:k+3])
    return M

@njit(cache=True)
def retract(R,x,inc,arm):
    # E, SE, TFG, TG. Differentiated powers integrate J_left and J_right.
    A,J=rotation(inc[:3])
    L=np.eye(18)
    L[:3,:3]=J
    y=x+inc[3:]
    if arm>=1:
        M=cross(inc[:3])
        for k in (3,6):
            y[k-3:k]=x[k-3:k]+J@inc[k:k+3]
            L[k:k+3,k:k+3]=J
            term=inc[k:k+3].copy()
            B=np.zeros((3,3))
            for i in range(2,36):
                B=(M@B-cross(term))/i
                L[k:k+3,:3]+=B
                term=M@term/i
                if np.max(np.abs(B))<1.e-14 and np.max(np.abs(term))<1.e-14:
                    break
    if arm>=2:
        full=arm==3
        U=np.zeros((9,9))
        for k in (0,3,6):
            U[k:k+3,k:k+3]=R
        # J_r(ad) on world-rotated bias increment, then return to body.
        B=algebra(inc[:9],full)
        term=U@inc[9:]
        D=np.zeros((9,18))
        D[:,9:]=U
        for i in range(2,36):
            tmp=-B@D
            tmp[:,:9]+=algebra(term,full) if full else 0.*B
            if not full:
                for k in (0,3,6):
                    tmp[k:k+3,:3]+=cross(term[k:k+3])
            D=tmp/i
            term=-B@term/i
            L[9:,:]+=U.T@D
            y[6:]+=U.T@term
            if np.max(np.abs(D))<1.e-14 and np.max(np.abs(term))<1.e-14:
                break
    return A@R,y,L

@njit(cache=True)
def radio(R,x,lever,a,b,diff):
    arm=R@lever
    q=x[3:6]+arm
    da=q-a
    na=max(np.sqrt(da@da),1.e-10)
    y=na; h=da/na
    if diff:
        db=q-b
        nb=max(np.sqrt(db@db),1.e-10)
        y=nb-na; h=db/nb-h
    Hx=np.zeros(18)
    Hx[:3]=-h@cross(arm)
    Hx[6:9]=h
    return y,Hx

@njit(cache=True,nogil=True)
def forward(R,x,P,Q,u,lever,idx,a,b,diff,y,sigma,arm,reset_arm):
    p=np.zeros((len(u),3))
    j=0
    robust=0
    maxrot=0.
    for k in range(len(u)):
        R,x,F=propagate(R,x,u[k])
        P=F@P@F.T+Q
        while j<len(idx) and idx[j]==k+1:
            pred,h=radio(R,x,lever,a[j],b[j],diff)
            r=y[j]-pred
            l=P@h
            s=sigma[j]**2
            factor=max(1.,abs(r)/(2.*np.sqrt(s+h@l)))
            robust+=int(factor>1)
            K=l/(s*factor+h@l)
            inc=K*r
            maxrot=max(maxrot,np.sqrt(inc[:3]@inc[:3]))
            if reset_arm!=arm:
                _,_,M=retract(R,x,inc,reset_arm)
            R,x,L=retract(R,x,inc,arm)
            P=P-np.outer(K,l)
            if reset_arm==arm:
                P=L@P@L.T
            else:
                P=M@P@M.T
            P=.5*(P+P.T)
            j+=1
        p[k]=x[3:6]
    assert j==len(y)
    return R,x,P,p,robust,maxrot

def replay(d,row,source,arm,freeze=False,reset=None,yaw_sd=1.05):
    if reset is None: reset=arm
    v=row[[f's{i}' for i in range(21)]].to_numpy(float)
    R=v[:9].reshape(3,3).copy()
    x=np.r_[v[9:],Z]
    if source!='joint': x[6:9]=getattr(d,source)
    P=np.diag(np.array([.08,.08,yaw_sd]+[.4]*3+[.3]*3+[0. if freeze else .015]*3+[.15]*3+[0.]*3)**2)
    Q=dt*np.diag(np.repeat([.005,.08,0.,0. if freeze else .0001,.002,0.],3)**2)
    i=d.five
    B=d.a if d.b is None else d.b
    R,x,P,p,rob,mx=forward(R,x,P,Q,d.avg[H:],d.lever,d.idx[i:]-H,np.ascontiguousarray(d.a[i:]),
        np.ascontiguousarray(B[i:]),d.b is not None,d.y[i:].copy(),d.sigma[i:].copy(),arm,reset)
    assert np.isfinite(P).all() and np.isfinite(p).all()
    err=np.linalg.norm(p-d.truth[H+1:],axis=1)
    return dict(name=d.name,site=d.site,source=source,method='frozen' if freeze else ['E','SE','TFG','TG'][arm],
        reset_method=['E','SE','TFG','TG'][reset],rmse=np.sqrt(np.mean(err**2)),end=err[-1],
        angle=angle(R.T@d.ref(15.).as_matrix()) if d.ref else np.nan,
        retro=relative(d,x[6:9],H),bgx=x[6],bgy=x[7],bgz=x[8],virtual=np.linalg.norm(x[12:]),
        robust=rob,packets=len(d.y)-i,max_step=np.degrees(mx),min_eig=np.linalg.eigvalsh(P)[0])

def one(row):
    d=load(row['name'])
    out=[replay(d,row,s,k) for s in ['near','history','zero','joint'] for k in range(4)]
    out.append(replay(d,row,'history',0,True))
    print(d.name,round(time.monotonic()-tick,1),flush=True)
    return out

if __name__=='__main__':
    tick=time.monotonic()
    rows=[r for _,r in pd.read_csv(OUT/'batch.csv').query("source=='joint'").iterrows()]
    warm=one(rows[0])
    with ThreadPoolExecutor(4) as pool:
        data=warm+sum(pool.map(one,rows[1:]),[])
    df=pd.DataFrame(data)
    df.to_csv(OUT/'replay.csv',index=False,float_format='%.13g')
    print(df.groupby(['site','source','method'])[['rmse','angle','retro']].median().round(4))
