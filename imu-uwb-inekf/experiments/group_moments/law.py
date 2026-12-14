"""Common physical samples, prior transformations and independent quadrature at fixed inputs."""
from trial import *
from probe import snapshots
from scipy.special import roots_hermitenorm,ndtri
from scipy.stats import qmc

def mat(p):
    n=len(p)
    t=np.linalg.norm(p,axis=1)[:,None,None]
    W=np.zeros((n,3,3))
    W[:,0,1],W[:,0,2],W[:,1,2]=-p[:,2],p[:,1],-p[:,0]
    W-=W.transpose(0,2,1).copy()
    return np.eye(3)+.5*np.sinc(t/(2*np.pi))**2*W+((1-np.sinc(t/np.pi))/t**2)*(W@W)

def direct(P,W,g,xyz,weight):
    # Integrate over rotation only. The residual conditional covariance is analytic.
    C=np.linalg.cholesky(P[:3,:3])
    T=np.linalg.solve(C,P[:3,:]).T
    R=P-T@T.T
    rng=xyz@C.T
    jg=g@mat(rng)
    v=jg@W
    m=(v*(xyz@T.T)).sum(axis=1)
    x=m@weight
    return x,weight@(m*m+(v@R*v).sum(axis=1))-x*x, (weight*m)@(xyz@T.T)+(weight@v)@R

def gh(P,W,g,s=53):
    # Independent scalar integration without the closed form.
    z,w=roots_hermitenorm(s)
    w=w/w.sum()
    a=np.sqrt(P[2,2])
    h=P[:,2]/a
    t=z*a
    gr=np.stack([np.sinc(t/np.pi)*g[0]+.5*t*np.sinc(t/(2*np.pi))**2*g[1],
                 np.sinc(t/np.pi)*g[1]-.5*t*np.sinc(t/(2*np.pi))**2*g[0],0*t+g[2]],axis=1)
    v=gr@W
    m=z*(v@h)
    mu=w@m
    C=P-np.outer(h,h)
    return mu,w@(m*m+(v@C*v).sum(axis=1))-mu*mu,(w@(m*z))*h+(w@v)@C

def law(d,ss,z,ang):
    rows=[]
    for row in ss:
        i,m=row[:2].astype(int)
        R,x,P=row[2:11].reshape(3,3),row[11:23],row[23:].reshape(15,15)
        y,A,l=d['Y'][m],d['A'],d['l']
        t=(i+1)*DT
        a,b,W=project(R,x,y,A,l,t,3)
        g=b/np.linalg.norm(b)-a/np.linalg.norm(a)
        mu,v,u=yaw_stats(P,W,g)
        diff=lambda r:max(abs(mu-r[0]),abs(v-r[1]),abs(u-r[2]).max())
        err=diff(gh(P,W,g,83))
        assert err<5e-10,err
        # 3-D cubature. Vertical last in this independent Cholesky.
        axes=[roots_hermitenorm(n) for n in (4,4,21)]
        points,weights=zip(*axes)
        p3=np.array(np.meshgrid(*points,indexing='ij')).reshape(3,-1).T
        wt=np.array(np.meshgrid(*weights,indexing='ij')).reshape(3,-1).prod(axis=0)
        gm,gv,gu=direct(P,W,g,p3,wt/wt.sum())
        f=np.linalg.norm(b)-np.linalg.norm(a)-y[3]
        yy=np.degrees(u[2]*(f+mu)/(v+d['r']))
        gg=np.degrees(gu[2]*(f+gm)/(gv+d['r']))
        out=dict(name=d['name'],angle=ang,packet=m,t=y[0],sd=np.sqrt(P[2,2]),exact_error=err,
                 dh=mu-gm,dv=v-gv,cross=np.linalg.norm(u-gu),dz=yy-gg)
        C=np.linalg.cholesky(P)
        e=z@C.T
        phi=e[:,:3]
        s=R@l
        disp=e[:,6:9]+(y[0]-t)*e[:,3:6]
        arm=Rotation.from_rotvec(phi).apply(s)-s
        real=disp+arm
        # Same world-additive draws expressed on the principal group branch.
        principal=Rotation.from_rotvec(phi).as_rotvec()
        J=mat(principal)
        group=np.linalg.solve(J,disp[:,:,None])[:,:,0]
        w=group+np.cross(principal,s)
        back=np.einsum('ijk,ik->ij',J,w)
        # Alternative law induced by group injection of the original unwrapped Gaussian.
        latent=np.einsum('ijk,ik->ij',mat(phi),e@W.T)
        def h(q):
            return np.linalg.norm(b+q,axis=1)-np.linalg.norm(a+q,axis=1)
        ha,hb,hg=h(real),h(back),h(latent)
        pa,pb=[(e[:,2]-e[:,2].mean())@q/len(e) for q in (ha,hb)]
        out.update(mapping=abs(back-real).max(),same_y=abs(ha-hb).max(),same_cross=abs(pa-pb),
                   outside=(np.linalg.norm(phi,axis=1)>np.pi).mean(),
                   rms_prior=np.sqrt(np.mean((ha-hg)**2)/d['r']),
                   scale=np.sqrt(np.mean(latent[:,:2]**2)/np.mean(real[:,:2]**2)))
        rows.append(out)
    return rows

if __name__=='__main__':
    z=ndtri(qmc.Sobol(15,scramble=True,seed=704).random_base2(12))
    rows=[]
    for name in EXTRA+OLD:
        d=data(name)
        d['name']=name
        for a in [None,180]:
            ss=snapshots(*initial(d,a),*(d[k] for k in ['U','Y','idx','A','l','r']))
            rows+=law(d,ss,z,a or 'natural')
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'law.csv',index=False,float_format='%.12g')
    print(df[['exact_error','mapping','same_y','same_cross']].max())
    print(df.groupby(df.packet==0)[['outside','rms_prior','scale','dz']].agg(lambda a:np.median(abs(a))))
