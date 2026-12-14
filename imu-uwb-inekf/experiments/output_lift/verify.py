"""Compare fast moment formulas with explicit full tangent nodes and direct injection."""
from study import *
from probe import snapshots
from scipy.spatial.transform import Rotation

def check(name):
    d=data(name)
    err=np.zeros(4)
    affine=0.
    for row in snapshots(*initial(d,None),*(d[k] for k in ['U','Y','idx','A','l','r'])):
        i,m=row[:2].astype(int)
        R,x,P=row[2:11].reshape(3,3),row[11:23],row[23:].reshape(15,15)
        y,A,l,t=d['Y'][m],d['A'],d['l'],(i+1)*DT
        lag=y[0]-t
        s=R@l
        q=x[3:6]+lag*x[:3]+s
        f,H=observation(R,x,y,A,l,t)
        # Direct full displacement from conditional tangent at each quadrature node.
        for mode in [1,2,3,4]:
            dim=3 if mode==1 else 6
            nodes,wt=grid(dim,9,2)
            mu,var,c=moments(R,x,P,y,A,l,t,mode,nodes,wt,8)
            W=np.zeros((dim,15))
            if dim==6:
                W[:3,:3]=np.eye(3)[[2,0,1]]
            W[-3:,:3]=-sk(s)
            W[-3:,3:6]=lag*np.eye(3)
            W[-3:,6:9]=np.eye(3)
            C=np.linalg.cholesky(W@P@W.T)
            xi=nodes@np.linalg.solve(C,W@P)
            phi=xi[:,:3]
            add=xi[:,6:9]+lag*xi[:,3:6]
            delta=np.cross(phi,s)+add
            if mode>1:
                delta=Rotation.from_rotvec(phi).apply(s)-s+add
                if mode!=4:
                    # Integral of the exponential for the position part.
                    z,w=np.polynomial.legendre.leggauss(18)
                    delta-=add
                    for u,weight in zip((z+1)/2,w/2):
                        delta+=weight*Rotation.from_rotvec(phi*u).apply(add)
            b,a=A[int(y[2])],A[int(y[1])]
            pred=np.linalg.norm(q+delta-b,axis=1)-np.linalg.norm(q+delta-a,axis=1)-y[3]
            if mode==2:
                pred=f+delta@H[6:9]
            ref=pred@wt
            diff=max(abs(mu-ref),abs(var-wt@((pred-ref)**2)),max(abs(c-xi.T@(wt*pred))))
            err[mode-1]=max(err[mode-1],diff)
            affine=max(affine,abs(wt@((xi@H)**2)-H@P@H),max(abs(xi.T@(wt*(xi@H))-P@H)))
    assert max(err)<1e-9 and affine<1e-9
    return dict(name=name,affine=affine,**dict(zip('DGFA',err)))

if __name__=='__main__':
    df=pd.DataFrame([check(n) for n in HOLD])
    df.to_csv(OUT/'verification.csv',index=False)
    print(df.iloc[:,1:].max())
    raw=pd.read_csv(OUT/'one_packet.csv')
    fine=pd.read_csv(OUT/'first_fine.csv')
    assert len(raw)==336 and len(fine)==48 and fine.packet.eq(0).all()
    for g in (fine,raw[raw.packet!=0]):
        v=g.pivot(index=['name','angle','packet'],columns='rep',values=['DminusL','FminusL','Drms','Frms'])
        print(len(v),v.T.groupby(level=0).mean().T.abs().median())
        print((v.FminusL[0]-v.FminusL[1]).abs().max())
