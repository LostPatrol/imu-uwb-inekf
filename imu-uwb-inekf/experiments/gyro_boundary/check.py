"""Independent small checks of the analytic tangent and the group action."""
from replay import *
from scipy.linalg import expm
from scipy.optimize._numdiff import approx_derivative

def checks():
    rng=np.random.default_rng(125)
    R=exp(np.array([1.,.1,-.8]))
    x=rng.normal(size=15)*.2
    u=np.array([.4,-.9,9.8,.05,.3,-.5])
    b=rng.normal(size=18)*.32
    z=np.zeros(18)
    r,y,F=propagate(R,x,u)
    def f(a):
        C,t,_=propagate(exp(a[:3])@R,x+a[3:],u)
        return np.r_[log(C@r.T),t-y]
    errors={'dynamics':abs(approx_derivative(f,z)-F).max()}
    for diff in [False,True]:
        args=(x[:3],u[:3],u[3:],diff)
        def h(a):
            return radio(exp(a[:3])@R,x+a[3:],*args)[0]
        errors['radio_'+str(diff)]=abs(approx_derivative(h,z)-radio(R,x,*args)[1]).max()
    for k in range(4):
        C,t,L=retract(R,x,b,k)
        def q(a):
            V,g,_=retract(R,x,a,k)
            return np.r_[log(V@C.T),g-t]
        errors[f'reset_{k}']=abs(approx_derivative(q,b)-L).max()
        errors[f'identity_{k}']=abs(retract(R,x,z,k)[2]-np.eye(18)).max()
        if k>=2:
            # Compare with right group action exp(eta) Xhat in non-centred coordinates.
            def adj(A,v,p):
                out=np.kron(np.eye(3),A)
                if k==3:
                    out[3:6,:3]=hat(v)@A
                    out[6:9,:3]=hat(p)@A
                return out
            B=adj(R,x[:3],x[3:6])
            eta=b[:9].copy()
            eta[3:6]+=hat(x[:3])@b[:3]
            eta[6:]+=hat(x[3:6])@b[:3]
            Q=np.zeros((10,10)); Q[:9,:9]=algebra(eta,k==3)
            Q[:9,9]=-B@b[9:]
            m=expm(Q)
            bias=np.linalg.solve(adj(C,t[:3],t[3:6]),m[:9,:9]@B@x[6:]-m[:9,9])
            errors[f'action_{k}']=abs(bias-t[6:]).max()
    d=load('isas_walk3_recovery')
    v=np.arange(15)*.01
    errors['batch']=abs(approx_derivative(lambda a:model(d,a,R,None)[0],v,abs_step=2.e-6)-model(d,v,R,None)[1]).max()
    print(errors,flush=True)
    assert max(errors.values())<5.e-6
    (OUT/'checks.json').write_text(json.dumps(errors,indent=2)+'\n')
if __name__=='__main__': checks()
