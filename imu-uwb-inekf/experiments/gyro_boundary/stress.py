"""Post hoc nonlinear witness, prior sensitivity and fixed-step rank checks."""
from replay import *
from concurrent.futures import ProcessPoolExecutor

def test(row):
    d=load(row['name'])
    joint,state=solve(d,'joint')
    assert abs(joint['cost']-row.cost)<1.e-6
    x,seed,axis,R=d.profile
    out=[]
    # Weakest axis of conditional data Jacobian, body frame.
    def residual(q,bg):
        r,J,_=model(d,q,seed,bg)
        z=np.sqrt(np.maximum(4*np.abs(r)-4,4))
        residual.J=np.vstack([J[:,:12]*np.where(abs(r)>2,2/z,1.)[:,None],L])
        return np.r_[np.where(abs(r)>2,np.sign(r)*z,r),L@q]
    for prior,sign in [(p,k) for p in ('free','physical') for k in (-1,0,1)]:
        L=np.diag(1/np.r_[.24,.24,[1.e5]*7,[.15]*3]) if prior=='physical' else np.empty((0,12))
        b=x[12:]+sign*.015*axis
        fit=least_squares(lambda q:residual(q,b),x[:12],jac=lambda q:residual.J,
                          x_scale='jac',max_nfev=100,ftol=1.e-9)
        out.append(dict(name=d.name,site=d.site,prior=prior,sign=sign,cost=fit.cost,success=fit.success,
            relative=relative(d,b,H),gravity_alignment=abs(axis@R[2]),ba=np.linalg.norm(fit.x[9:]),
            rot_change=angle(exp(fit.x[:3])@exp(-x[:3])),
            signal=angle(chain(d.avg[H:],b)[0][-1].T@chain(d.avg[H:],x[12:])[0][-1])))
    extra=[]
    for yaw in [.26,.52]:
        for i in [0,1,2,3]:
            z=replay(d,row,'history',i,yaw_sd=yaw)
            z['yaw_sd']=yaw
            extra.append(z)
    return out,extra

def rank():
    rows=[]
    for N in [2,4,8,16]:
        for label,phase in [('Fourier',np.arange(N)*2*np.pi/N),('small',np.linspace(-.015*dt,.015*dt,N))]:
            A=[]
            for a in (I[2],I[0]):
                for phi in phase:
                    w=-phi*a
                    A.append(np.hstack([exp(k*w)@jl(w) for k in range(N)]))
            A=np.vstack(A)
            s=np.linalg.svd(A,compute_uv=False)
            rows.append(dict(N=N,case=label,cols=3*N,rank=np.linalg.matrix_rank(A),rel_min=s[-1]/s[0]))
            if label=='Fourier':
                assert np.linalg.matrix_rank(A)==3*N
    # Direct finite differences of the exact product at a nonzero bias.
    N=6; b=np.array([.01,-.02,.005])
    def Q(w): return chain(np.c_[np.zeros((N,3)),w.reshape(N,3)],b)[0][-1]
    Q0=Q(np.zeros(N*3))
    from scipy.optimize._numdiff import approx_derivative
    D=approx_derivative(lambda w:log(Q(w)@Q0.T),np.zeros(N*3))
    err=np.max(abs(D-np.hstack([dt*exp(-dt*k*b)@jl(-dt*b) for k in range(N)])))
    assert err<1.e-9
    print('rank derivative check',err)
    pd.DataFrame(rows).to_csv(OUT/'rank.csv',index=False)

if __name__=='__main__':
    rank()
    rows=[r for _,r in pd.read_csv(OUT/'batch.csv').query("source=='joint'").iterrows()]
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(test,rows))
    for table,fn in zip(zip(*results),['witness','priors']):
        df=pd.DataFrame(sum(table,[]))
        df.to_csv(OUT/(fn+'.csv'),index=False,float_format='%.13g')
