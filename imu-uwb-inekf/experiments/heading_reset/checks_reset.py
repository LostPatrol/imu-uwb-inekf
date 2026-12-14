"""Independent Lie-coordinate derivatives, moment identity and replay invariants."""
from recovery_study import *
from scipy.spatial.transform import Rotation
from scipy.linalg import expm

def jacobian(rng):
    X = np.eye(5)
    X[:3,:3] = Rotation.random(random_state=rng).as_matrix()
    X[:3,3:] = rng.standard_normal((3,2))*3.
    d = rng.normal(size=15)*np.repeat([.4,.5,1.5,.001,.04],3)
    def endpoint(a):
        q = m.k.mapping(X)@a
        L = np.zeros((5,5))
        L[:3,:3] = m.k.skew(q[:3])
        L[:3,3:] = q[3:9].reshape(2,3).T
        return expm(L)@X
    Y = endpoint(d)
    _,g,_,D = m.maps(X,d)
    np.testing.assert_allclose(g,Y,atol=1e-11)
    def local(a):
        Z = endpoint(d+a)
        return np.r_[Rotation.from_matrix(Y[:3,:3].T@Z[:3,:3]).as_rotvec(),
                     (Z[:3,3:]-Y[:3,3:]).T.flatten(),a[9:]]
    J = np.stack([(local(e)-local(-e))/2e-6 for e in 1e-6*np.eye(15)],axis=1)
    return np.max(np.abs(D-J))


def translation():
    """With zero rotation increment the translation block is exactly -[dx]R/2."""
    X = np.eye(5)
    X[:3,:3] = Rotation.from_rotvec([.1,.2,-.7]).as_matrix()
    X[:3,4] = [9.,4.,-.7]
    d = np.zeros(15)
    d[3:9] = [1.,1.,0.,2.,0.,0.]
    P = np.diag(np.repeat([.2,.4,.1,.01,.15],3)**2)
    _,_,_,D = m.maps(X,d)
    for j in [3,6]:
        np.testing.assert_allclose(D[j:j+3,:3],-.5*m.k.skew(d[j:j+3])@X[:3,:3],atol=1e-12)
    d[3:6] = 0.  # Isolate pure position after verifying both differential blocks.
    values = []
    for name in ['GG','EE','GE','Moment','NoP','NoV']:
        Y,Pg,_,_ = reset(X,d,P,MODES[name],1,.15**2)
        W = m.k.inverse_mapping(Y)
        S = W@Pg@W.T
        # One extra orthogonal observation, zero lever and 20 cm residual.
        gradient = np.eye(15)[7]
        K = S@gradient/(S[7,7]+.15**2)
        yaw_axis = X[2,:3]
        values.append(dict(method=name,sd_y=np.sqrt(S[7,7]),dp_angle_norm=np.linalg.norm(S[6:9,:3]),
                           vertical_correction_deg=np.degrees(.20*yaw_axis@K[:3])))
    by_mode = {row['method']:row['vertical_correction_deg'] for row in values}
    np.testing.assert_allclose(by_mode['GG'],np.degrees(.2*.04/(.05+.15**2)),atol=1.e-10)
    np.testing.assert_allclose([by_mode[k] for k in ['Moment','GE','NoP','EE']],0.,atol=1.e-10)
    return values


def physical_gaussian(rng):
    """Controlled assumed posterior, not evidence that physical errors are Gaussian in data."""
    X = np.eye(5)
    d = np.zeros(15)
    d[:3] = [.02,-.04,.20]
    d[3:9] = [.2,.5,.1,2.,.5,-.2]
    P = np.diag(np.repeat([.07,.12,.05,.005,.02],3)**2)
    eps = rng.multivariate_normal(np.zeros(15),P,60000)
    e,g,De,Dg = m.maps(X,d)
    samples = eps.copy()
    samples[:,:3] = (Rotation.from_rotvec(d[:3]).inv()*Rotation.from_rotvec(d[:3]+eps[:,:3])).as_rotvec()
    samples[:,3:9] += (e[:3,3:]-g[:3,3:]).T.ravel()
    empirical = samples.T@samples/len(samples)
    rows = []
    for method in ['GG','GE','Moment','Separate']:
        Y,Pg,_,_ = reset(X,d,P,(MODES|TRIAL)[method],1,.15**2)
        np.testing.assert_allclose(Y,g,atol=1e-12)
        A = m.k.inverse_mapping(Y)
        F = A@Pg@A.T
        rows.append(dict(method=method,relative_error=np.linalg.norm(F-empirical)/np.linalg.norm(empirical)))
        if method=='Moment':
            b = np.r_[np.zeros(3),(e[:3,3:]-g[:3,3:]).T.ravel(),np.zeros(6)]
            np.testing.assert_allclose(F,De@P@De.T+np.outer(b,b),atol=1.e-12)
            assert rows[-1]['relative_error']<.02
    return rows


def prefix(r):
    s,x,sd,_ = data(r)
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    # Exact baseline identity on the unmodified estimator path, including posterior yaw spread.
    original,old = estimate(s,x,sd,cue,spread)
    ctrl,current = replay(r,s,x,sd,'GG')
    delta = abs(old[:,:,:21]-current[:,:,:21]).max()
    np.testing.assert_allclose(ctrl[:,:21],original[:,:21],atol=1e-8)
    assert delta<1.e-8
    t,u,z,a,l = s
    short = t[t<=8],u[t<=8],z[z[:,0]<=8].copy(),a,l
    path,bank = replay(r,s,x,sd,'Moment')
    p,b = replay(r,short,x,sd,'Moment')
    err = max(abs(path[:len(p)]-p).max(),abs(bank[:,:len(p)]-b).max())
    assert err<1.e-9
    S,w = moments(r,path,bank)
    np.testing.assert_allclose(w.sum(0),1.,atol=1e-9)
    np.testing.assert_allclose(path[:,1:4],(w[:,:,None]*bank[:,:,1:4]).sum(0),atol=1e-8)
    eig = np.linalg.eigvalsh(S).min()
    assert eig>0.
    return dict(file=r.file,baseline=delta,prefix=err,min_eigen=eig)


if __name__=='__main__':
    lock()
    rng = np.random.default_rng(20261215)
    worst = max(jacobian(rng) for _ in range(32))
    print('maximum reset differential error',worst)
    assert worst<5e-8
    for name,rows in [('translation',translation()),('moment_check',physical_gaussian(rng))]:
        frame = pd.DataFrame(rows)
        print(frame.round(5))
        frame.to_csv(OUT/(name+'.csv'),index=False)
    df = pd.concat([legacy(),extra()]).sort_values(['restart','file'],ascending=[False,True]).groupby('dataset').head(1)
    table = pd.DataFrame(run(df,prefix,workers=2)).sort_values('file')
    table['derivative']=worst
    table.to_csv(OUT/'checks.csv',index=False)
    print(table)
