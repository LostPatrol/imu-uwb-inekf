"""Check the signed change of the *same* real observation at the first author update."""
import warnings
from author_pair import native, ours, np, pd, E, SHA, product


def check_sweep(filt,obs,anchors,h,ha,P,g,before,innovation):
    state = filt.X_hat
    def evaluate(step):
        return innovation(ours.author.SE3_2_exp(step)@state)
    eps = 1e-6
    numeric = np.array([(evaluate(e)-evaluate(-e))/(2*eps) for e in eps*np.eye(15)[:9]])
    np.testing.assert_allclose(numeric,h[:9],atol=2e-8,rtol=0.)
    B = -ours.author.SE3_2_adjoint(ours.author.SE3_2_inv(state))[6:9]
    np.testing.assert_allclose(g@B,ha[:9],atol=1e-12)
    v = B@P[:9,:]@h
    c = g[2]*v[2]
    radius = np.linalg.norm(g[:2])*np.linalg.norm(v[:2])
    rows = []
    for deg in range(360):
        x = np.radians(deg)
        S = np.array([[np.cos(x),-np.sin(x),0],[np.sin(x),np.cos(x),0],[0,0,1.]])
        D = np.eye(15)
        D[:9,:9] = np.kron(np.eye(3),S)
        X = state.copy()
        X[:3] = S@state[:3]
        cov = D@P@D.T
        estimator = ours.make_filter(X,cov,np.zeros(6))
        estimator.X_hat,estimator.P_hat = X.copy(),cov.copy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',DeprecationWarning)
            post,_,_,discard = estimator.correct(obs[1:],anchors@S.T)
        assert discard==0
        result = post.copy()
        result[:3] = S.T@post[:3]
        a = np.r_[(S@g)@B,np.zeros(6)]
        slope = 1.-(S@g)@v/(a@P@a+ours.AUTHOR_VARIANCE)
        rows.append((slope,innovation(result)/before))
    linear,actual = np.array(rows).T
    return dict(centre=c,amplitude=radius,fd_error=max(abs(numeric-h[:9])),
                predicted_above=int(sum(linear>1)),actual_above=int(sum(actual>1)),
                disagree=int(sum((linear>1)!=(actual>1))),max_diff=max(abs(linear-actual)))


def probe(layout,yaw,frame):
    name = f'const{layout}-trial4-tdoa2'
    data = native.load_raw(name,True)
    obs = data['radio'][0]
    t = obs[0]
    grid = np.unique(np.r_[data['times'],data['radio'][:,0]])
    j = np.searchsorted(grid,t)
    X = np.eye(5)
    X[:3,:3] = ours.author.SO3_exp(ours.author.SO3_log(data['original_rotation'])+[0.,0.,np.radians(yaw)])
    X[:3,4] = data['original_position']
    S = np.diag([-1.,-1.,1.]) if frame==180 else np.eye(3)
    X[:3] = S@X[:3]
    anchors = data['anchors']@S.T
    # The diagonal native P is invariant under this particular half-turn.
    filt = ours.make_filter(X,native.ORIGINAL_P,np.zeros(6))
    last = data['origin']
    for previous,stamp in zip(grid[:j+1],grid[1:j+2]):
        find = np.flatnonzero(data['times']==previous)
        if len(find):
            filt.predict(data['imu'][find[0]],stamp-last)
            last = stamp
    a,b = anchors[obs[1:3].astype(int)]
    def innovation(Y):
        q = Y[:3,4]+Y[:3,:3]@filt.t_uv
        return obs[3]-(np.linalg.norm(q-b)-np.linalg.norm(q-a))
    state,P = filt.X_hat.copy(),filt.P_hat.copy()
    q = state[:3,4]+state[:3,:3]@filt.t_uv
    g = (q-b)/np.linalg.norm(q-b)-(q-a)/np.linalg.norm(q-a)
    h = np.r_[np.cross(g,q),np.zeros(3),-g,np.zeros(6)]
    ha = np.zeros(15)
    ha[:9] = np.r_[np.zeros(6),-g]@ours.author.SE3_2_adjoint(ours.author.SE3_2_inv(state))
    slope = 1.-(h@P@ha)/(ha@P@ha+ours.AUTHOR_VARIANCE)
    before = innovation(state)
    sweep = None
    if frame==0:
        checks = check_sweep(filt,obs,anchors,h,ha,P,g,before,innovation)
        sweep = dict(name=name,log_offset=yaw,**checks)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',DeprecationWarning)
        post,_,_,discard = filt.correct(obs[1:],anchors)
    assert discard==0
    after = innovation(post)
    return dict(name=name,log_offset=yaw,frame=frame,t=t,A=int(obs[1]),B=int(obs[2]),
                before=before,after=after,ratio=after/before,linear=slope),sweep


if __name__=='__main__':
    assert ours.digest(ours.AUTHOR)==SHA
    rows,checks = zip(*(probe(*c) for c in product([1,2],[0,180],[0,180])))
    sweeps = [s for s in checks if s is not None]
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.before.to_numpy()[::2],table.before.to_numpy()[1::2],atol=1.e-12)
    table.to_csv(E/'first_packet.csv',index=False,float_format='%.12g')
    print(table.round(5).to_string(index=False))
    print(pd.DataFrame(sweeps).to_string(index=False))
    pd.DataFrame(sweeps).to_csv(E/'sweeps.csv',index=False,float_format='%.12g')
