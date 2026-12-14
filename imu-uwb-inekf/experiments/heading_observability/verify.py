"""Structural identities, sign and frame checks, and prefix equality."""
from opportunity import (np,m,Rotation,backward,design,guard_matrix,advance,D,estimate,
                         GUARD,CURVE,REPEAT,DIRECTION,SPEED,ALWAYS,HYBRID,RECOVER)
from observational_trials import pd,legacy,data,OUT,extra,HELD,lock
from frozen_panel import pilot,prepare

def jacobian_test():
    rng = np.random.default_rng(74)
    worst = 0.
    for i in range(12):
        R = Rotation.random(random_state=rng).as_matrix()
        u = rng.standard_normal(6)*np.array([1.,1.,1.,80.,80.,80.])
        dt = .01
        b = rng.standard_normal(6)*.02
        X = np.eye(5)
        X[:3,:3] = R
        X[:3,3:] = rng.normal(size=(3,2))
        def motion(e):
            A = X.copy()
            A[:3,:3] = Rotation.from_rotvec(e[:3]).as_matrix()@R
            A[:3,3:] += e[3:9].reshape(2,3).T
            return advance(A,np.eye(15),b+e[9:],u,dt,.2)[0]
        Y = motion(np.zeros(15))
        def delta(e):
            Z = motion(e)
            return np.r_[Rotation.from_matrix(Z[:3,:3]@Y[:3,:3].T).as_rotvec(),
                         (Z[:3,3:]-Y[:3,3:]).T.flatten(),e[9:]]
        F = np.stack([(delta(e)-delta(-e))/2e-6 for e in np.eye(15)*1e-6],axis=1)
        err = np.max(abs(backward(R,u,b,dt)@F-np.eye(15)))
        worst = max(worst,err)
        assert err<1e-7
    return worst


def theory():
    # Gravity-only motion, lever=0. A horizontal collinear geometry gives no yaw or y support.
    u = np.array([0.,0.,1.,0.,0.,0.])
    B = backward(np.eye(3),u,np.zeros(6),.01)
    G = np.zeros((15,15))
    for _ in range(200):
        G = np.exp(-.01)*(B.T@G@B)
        G[6,6] += 1/.15**2
    C,w = design(G)
    assert abs(w-1.)<1e-10 and abs(C[2,2]-1.)<1e-10
    # The limited correction must give a positive covariance equal to direct Joseph form.
    rng = np.random.default_rng(104)
    A = rng.normal(size=(15,15))
    P = A@A.T+.01*np.eye(15)
    H = rng.normal(size=(5,15))
    R = np.eye(5)*.15**2
    K = np.linalg.solve(H@P@H.T+R,H@P).T
    W = guard_matrix(np.eye(3),C,w)
    L = np.eye(15)-W
    M = np.eye(15)-W@K@H
    J = M@P@M.T+W@K@R@K.T@W.T
    V = K@H@P
    np.testing.assert_allclose(J,P-V+L@V@L.T,atol=1.e-11)
    assert np.min(np.linalg.eigvalsh(J))>0.
    return np.max(abs(J-(P-V+L@V@L.T)))


def check(r):
    s,state,sd,_ = data(r)
    t,u,z,a,l = s
    adj,scale,_ = prepare(s,state)
    path,b = estimate(s,state,sd)
    dif = abs(b[:,:,:21]-pilot(s,adj,sd,scale)).max()
    assert dif<1e-7
    prefix = t<=8.
    short = t[prefix],u[prefix],z[z[:,0]<=8.].copy(),a,l
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    err = 0.
    for method in [GUARD,SPEED,REPEAT|DIRECTION|SPEED|CURVE,SPEED|ALWAYS,HYBRID,RECOVER]:
        path,b = estimate(s,state,sd,cue,spread,method)
        stop,bank = estimate(short,state,sd,cue,spread,method)
        err = max(err,abs(path[:len(stop)]-stop).max(),abs(b[:,:len(stop)]-bank).max())
        assert err<1e-8
        assert b[:,:,21:25].min()>-1e-7 and b[:,:,21:25].max()<1.000001
    return dict(file=r.file,baseline=dif,prefix=err)


if __name__=='__main__':
    lock()
    print('inverse and Joseph',jacobian_test(),theory())
    df = legacy().sort_values('restart',ascending=False).groupby('dataset').head(1)
    rows = pd.concat([df,extra().query("restart").groupby('group').head(1)])
    result = pd.DataFrame([check(r) for r in rows.itertuples()])
    result.to_csv(OUT/'checks.csv',index=False)
    print(result)
