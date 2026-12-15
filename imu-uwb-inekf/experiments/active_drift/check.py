"""Independent propagation checks, full trust-region maximizers, physical prior invariance."""
from simulation import *
from scipy.optimize._numdiff import approx_derivative
import json

rng = np.random.default_rng(127)
N = rng.standard_normal
checks = {}


def test(key,value,tol):
    checks[key] = max(float(value),checks.get(key,0.))
    assert value<tol,(key,value,tol)


def exact():
    n = 220
    rates = np.cumsum(.09*N((n,3)),0)
    a = (exp(N(3)),N(3),N(3),.01*N(3),.1*N(3))
    b = (exp(N(3)),N(3),N(3),.01*N(3),.1*N(3))
    d,dv = .25*N(3),.25*N(3)
    rms = 1.2
    c,K,base,rho = pair_set(a,b,rates,d,dv,rms)
    value,opt = worst_pair(a,b,rates,d,dv,rms)
    for acc in (base,opt):
        x = np.r_[a[1],a[2],a[3],a[4],Z]
        y = np.r_[b[1],b[2],b[3],b[4],Z]
        R,S = a[0].copy(),b[0].copy()
        for ar,w in zip(acc,rates):
            mid = R@exp(.5*dt*(w-a[3]))
            u = np.r_[mid.T@(ar-G)+a[4],w]
            R,x,_ = propagate(R,x,u)
            S,y,_ = propagate(S,y,u)
        test('position',np.linalg.norm(x[3:6]-a[2]-n*dt*a[1]-d),1.e-9)
        test('velocity',np.linalg.norm(x[:3]-a[1]-dv),1.e-9)
        test('finite_pair',np.linalg.norm(y[3:6]-x[3:6]-c-K@((acc-base)/rho).ravel()),1.e-9)
    test('attained',abs(np.linalg.norm(y[3:6]-x[3:6])-value),1.e-9)
    test('energy',abs(np.linalg.norm(opt)/np.sqrt(n)-rms),1.e-9)
    test('equal_gyro',np.linalg.norm(pair_set(a,(*b[:3],a[3],b[4]),rates,d,dv,rms)[1]),1.e-9)


def derivative():
    R = exp(N(3))
    B,base,q = future(2.,.12*N(3),.12*N(3),1.2,R)
    u = N(3)
    u /= np.linalg.norm(u)
    acc = base+q[:,None]*u
    imu = np.c_[(acc-G)@R,np.zeros_like(acc)]
    def end(dx):
        return terminal((exp(dx[:3])@R,*dx[3:].reshape(4,3)),imu)
    J = approx_derivative(end,np.zeros(15))
    test('physical_derivative',np.max(abs(J-B[0]-np.einsum('i,ijk->jk',u,B[1:]))),1.e-6)


def covariance():
    _,anc,p,sd = list(scenes())[9]
    u = dict(actions())['r1t0']
    P,_,_,y,_,_ = planned(I,p,u,anc,IDS,IDX,sd,SIG)
    S = exp(np.array([0.,0.,1.38]))
    v = np.array([120.,-185.,8.])
    Ps,_,_,ys,_,_ = planned(S,S@p+v,u,anc@S.T+v,IDS,IDX,sd,SIG)
    test('basis',abs(design(P,B)[0]-design(Ps,future(T,S@GOAL,Z,RMS,S)[0])[0]),1.e-6)
    test('measurements',np.max(abs(y-ys)),1.e-9)
    a,b = [np.ascontiguousarray(anc[c]) for c in IDS.T]
    test('ideal',np.max(abs(y-ideal(p,u,a,b,IDX,arm))),1.e-9)
    for mode in (0,1):
        R,x,C,_,_,_ = forward(I,np.r_[Z,p,np.zeros(9)],np.diag(np.r_[sd,Z]**2),np.zeros((18,18)),
                        u,arm,IDX,a,b,True,y,np.full(len(y),SIG),mode,mode)
        test('batch_vs_riccati',np.max(abs(C[:15,:15]-P)),1.e-9)
    X = (exp(.3*N(3)),N(3),N(3),N(3)*.01,N(3)*.1)
    p0,L = outage(X[0],np.r_[*X[1:],Z],BASE,SHAPE)
    h = N(3)
    h /= np.linalg.norm(h)
    imu = np.c_[BASE+SHAPE[:,None]*h-G,np.zeros_like(BASE)]
    test('nonlinear_future',np.linalg.norm(p0+L@h-terminal(X,imu)),1.e-9)


if __name__=='__main__':
    for i in range(8):
        exact()
        derivative()
        M = N((45,3))
        b = N(45)
        score,z = trust(b,M)
        grad = M.T@(b+M@z)
        test('dual',np.linalg.norm(grad-(grad@z)*z),1.e-9)
        assert z@grad>=np.linalg.norm(M,2)**2-1.e-9
    test('hard_case',abs(trust(Z,I)[0]-1),1.e-12)
    covariance()
    print(checks)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
