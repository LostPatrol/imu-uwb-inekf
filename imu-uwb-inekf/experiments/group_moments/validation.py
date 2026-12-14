"""Independent equation checks using propagated sigma states, inverse rotations and SciPy."""
from trial import *
from manifold import propagate,measure
from probe import snapshots

def jmat(phi):
    J=np.zeros((len(phi),3,3))
    roots,w=np.polynomial.legendre.leggauss(16)
    for z,b in zip((1+roots)/2,w/2):
        J+=b*Rotation.from_rotvec(phi*z).as_matrix()
    return J

def check(d,row):
    i,m=row[:2].astype(int)
    P=row[23:].reshape(15,15)
    R,x=row[2:11].reshape(3,3),row[11:23]
    y,A,l,u=d['Y'][m],d['A'],d['l'],d['U'][i]
    t=(i+1)*DT
    h=lambda q:np.linalg.norm(q-A[int(y[2])],axis=-1)-np.linalg.norm(q-A[int(y[1])],axis=-1)-y[3]
    def sigma(C,alpha):
        k=len(C)
        return np.vstack([C.T,-C.T,np.zeros(k)])*alpha*np.sqrt(k)
    def mx(dx,fs,alpha,beta,tgt):
        w=np.full(len(dx),1./(alpha*alpha*(len(dx)-1)))
        w[-1]=1.-1./(alpha**2)
        mu=fs@w
        w[-1]+=1-alpha**2+beta
        return max(abs(mu-tgt[0]),abs((fs-mu)**2@w-tgt[1]),abs((w*(fs-mu))@dx-tgt[2]).max())
    scores={}
    for group in [False,True]:
        alpha=.25
        z=sigma(np.linalg.cholesky(P),alpha)
        dR=Rotation.from_rotvec(z[:,:3]).as_matrix()@R
        w=z[:,3:6]
        p=z[:,6:9]
        if group:
            J=jmat(z[:,:3])
            w=np.einsum('ijk,ik->ij',J,w)
            p=np.einsum('ijk,ik->ij',J,p)
        pos=x[3:6]+p
        vel=x[:3]+w
        q=pos+(y[0]-t)*vel+dR@l
        scores['observe'+str(group)]=mx(z,h(q),alpha,2.,measure(R,x,P,y,A,l,t,group,alpha))
        bias=x[6:]+z[:,9:]
        R2=dR@Rotation.from_rotvec((u[:3]-bias[:,:3])*DT).as_matrix()
        a=np.einsum('ijk,ik->ij',dR,u[3:]-bias[:,3:])-9.81*cm.Z
        p2=pos+DT*vel+.5*DT**2*a
        v2=vel+a*DT
        phi=Rotation.from_matrix(R2@R2[-1].T).as_rotvec()
        pv=p2-p2[-1]
        vv=v2-v2[-1]
        if group:
            J=jmat(phi)
            pv=np.linalg.solve(J,pv[...,None])[...,0]
            vv=np.linalg.solve(J,vv[...,None])[...,0]
        stack=np.c_[phi,vv,pv,z[:,9:]]
        C=Q+stack.T@stack/(30*alpha**2)
        Rp,xp,Pp=propagate(R,x,P,u,group,alpha)
        scores['propagate'+str(group)]=max(abs(C-Pp).max(),abs(Rp-R2[-1]).max(),
                                              abs(xp-np.r_[v2[-1],p2[-1],bias[-1]]).max())
    a,b,W=project(R,x,y,A,l,t,6)
    C=np.linalg.cholesky(W@P@W.T)
    for alpha,beta,method in [(1.,0.,'CK'),(.5,2.,'UT')]:
        node=sigma(C,alpha)
        xi=node@np.linalg.solve(C.T,np.linalg.solve(C,W@P))
        arm=Rotation.from_rotvec(xi[:,:3]).apply(R@l)
        delta=np.einsum('ijk,ik->ij',jmat(xi[:,:3]),xi[:,6:9]+(y[0]-t)*xi[:,3:6])
        q=x[3:6]+(y[0]-t)*x[:3]+arm+delta
        scores[method]=mx(xi,h(q),alpha,beta,ut(R,x,P,y,A,l,t,alpha,beta))
    assert max(scores.values())<1.e-9,scores
    return scores

if __name__=='__main__':
    rows=[]
    for name in ['V12','V23','M33','D21','B22','U12','T43']:
        d=data(name)
        for ang in [None,180]:
            ss=snapshots(*initial(d,ang),*(d[k] for k in ['U','Y','idx','A','l','r']))
            for row in ss:
                rows.append(dict(name=name,angle=ang or 'natural',packet=int(row[1]),**check(d,row)))
    tab=pd.DataFrame(rows)
    print(tab.iloc[:,3:].max())
    tab.to_csv(OUT/'validation.csv',index=False)
