"""Common-prior, one-measurement comparison. No optical reference in integration."""
from study import *
from scipy.special import ndtri
from scipy.stats import qmc
from scipy.spatial.transform import Rotation

@njit(cache=True)
def snapshots(R,x,P,U,Y,idx,A,l,r):
    targets=np.array([0,5,25,50,100,250,500])
    out=np.empty((7,248))
    j=0
    for i in range(len(U)):
        R,x,F=predict(R,x,U[i])
        P=F@P@F.T+Q
        for m in range(idx[i],idx[i+1]):
            if j<len(targets) and i>=targets[j]:
                out[j,0:2]=(i,m)
                out[j,2:11]=R.flatten()
                out[j,11:23]=x
                out[j,23:]=P.flatten()
                j+=1
                if j==len(targets):
                    return out
            f,H=observation(R,x,Y[m],A,l,(i+1)*DT)
            u=P@H
            v=H@u
            nis=f*f/(v+r)
            if nis>25.:
                continue
            den=v+r*max(1.,np.sqrt(nis)/2)
            R,x,G=retract(R,x,-u*(f/den),1,1)
            P=G@(P-np.outer(u,u)/den)@G.T
            P=.5*(P+P.T)
    raise ValueError('missing snapshot')

def probe(d,row,points):
    i,m=row[:2].astype(int)
    R,x,P=row[2:11].reshape(3,3),row[11:23],row[23:].reshape(15,15)
    y,A,l,r=d['Y'][m],d['A'],d['l'],d['r']
    t=(i+1)*DT
    f,H=observation(R,x,y,A,l,t)
    a,b,W=project(R,x,y,A,l,t,6)
    C=np.linalg.cholesky(W@P@W.T)
    beta=np.linalg.solve(C,W@P[:,2])
    da,db=np.linalg.norm(a),np.linalg.norm(b)
    grad=b/db-a/da
    v=points@C.T
    phi,w=v[:,[1,2,0]],v[:,3:]
    z=v[:,0]
    mag=np.linalg.norm(phi,axis=1)[:,None]
    cp=np.cross(phi,w)
    inc=w+.5*np.sinc(mag/(2*np.pi))**2*cp+((1-np.sinc(mag/np.pi))/mag**2)*np.cross(phi,cp)
    def h(u):
        return np.linalg.norm(b+u,axis=1)-np.linalg.norm(a+u,axis=1)-y[3]
    L=f+w@grad
    D=h(w)
    F=h(inc)
    # Same random points for nonlinear and linear likelihoods. Add back the analytic linear answer.
    def posterior(val):
        s=-val**2/(2*r)
        weights=np.exp(s-s.max())
        weights/=weights.sum()
        return weights@z,1/(weights@weights)
    linear=-(P[2]@H)*f/(r+H@P@H)
    lp,el=posterior(L)
    dp,ed=posterior(D)
    fp,ef=posterior(F)
    info=dict(packet=m,t=y[0],nis=f*f/(r+H@P@H),ess=min(el,ed,ef),
              sd=np.degrees(np.sqrt(P[2,2])),L=np.degrees(linear),linearMC=np.degrees(lp-linear),
              DminusL=np.degrees(dp-lp),FminusL=np.degrees(fp-lp),
              Drms=np.sqrt(np.mean((D-L)**2)/r),Frms=np.sqrt(np.mean((F-L)**2)/r))
    assert abs(beta[0]-C[0,0])<1e-8
    # Compare split group displacement with a direct exponential action.
    k=32
    lhs=inc[:k]
    arm=R@l
    orig=w[:k]-np.cross(phi[:k],arm)
    rhs=np.stack([rot(p)[1].T@u for p,u in zip(phi[:k],orig)])+Rotation.from_rotvec(phi[:k]).apply(arm)-arm
    info['group_error']=abs(lhs-rhs).max()
    return info

def algebra(d):
    y=d['Y']
    # Reference trajectory for checking identities and actual packet support only.
    q=d['pos']+d['ref']@d['l']
    tag=np.array([np.interp(y[:,0],d['t'],u) for u in q.T]).T
    b,a=[d['A'][y[:,i].astype(int)] for i in (2,1)]
    B,A=[np.linalg.norm(tag-anchor,axis=1) for anchor in (b,a)]
    raw=B-A
    diff=2*((a-b)*tag).sum(axis=1)+((b-a)*(b+a)).sum(axis=1)
    def poly(z):
        return diff**2-2*z**2*(A**2+B**2)+z**4
    z=y[:,3]
    return dict(packets=len(z),rho_error=abs(diff-2*raw*A-raw**2).max(),
                poly_error=abs(poly(raw)).max(),mirror=abs(poly(raw)-poly(-raw)).max(),
                overbaseline=np.mean(abs(z)>np.linalg.norm(b-a,axis=1)),
                nearzero=np.mean(abs(z)<np.sqrt(d['r'])),
                opposite=np.mean(z*raw<0))

if __name__=='__main__':
    fine='fine' in sys.argv
    samples=[ndtri(qmc.Sobol(6,scramble=True,seed=s).random_base2(20 if fine else 16)) for s in [43,444]]
    rows,checks=[],[]
    for name in HOLD:
        d=data(name)
        checks.append(dict(name=name,**algebra(d)))
        for angle in [None,180]:
            snap=snapshots(*initial(d,angle),*(d[k] for k in ['U','Y','idx','A','l','r']))
            for row in (snap[:1] if fine else snap):
                for rep,sample in enumerate(samples):
                    rows.append(dict(name=name,angle=angle or 'natural',rep=rep,**probe(d,row,sample)))
        print(name,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/('first_fine.csv' if fine else 'one_packet.csv'),index=False,float_format='%.11g')
    if not fine:
        pd.DataFrame(checks).to_csv(OUT/'algebra.csv',index=False,float_format='%.11g')
    print(df[['ess','linearMC','DminusL','FminusL','Drms','Frms','group_error']].abs().describe())
