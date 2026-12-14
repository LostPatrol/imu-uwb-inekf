"""Stress the initial-mean assumption, keeping all sensors and event times unchanged."""
from dynamic import recordings, np, pd, Rotation, m, OUT, yaw, degrees, MODES, VAR, LEVER, STD
from absolute import replay_chunk, FORWARD, epoch
from concurrent.futures import ThreadPoolExecutor


def one(case):
    (path, X, truth, gt, z, anchors, t, imu), samples = case
    out = []
    for sy in (1., np.pi/12):
        std = STD.copy()
        std[2] = sy
        for i,delta in enumerate(samples):
            Y = X.copy()
            Y[:3,:3] = X[:3,:3]@Rotation.from_rotvec(delta[:3]*std[:3]).as_matrix()
            Y[:3,3] += delta[3:6]*std[3:6]
            Y[:3,4] += delta[6:9]*std[6:9]
            T = m.k.mapping(Y)
            S = T@np.diag(std**2)@T.T
            for key in ('GG','GX','EE'):
                mode = MODES[key]
                A, B, b = Y,S,np.zeros(6)
                if z[0,0]==t[0]:
                    A,B,b,_,_ = epoch(A,B,b,z[:1],anchors,LEVER,t[0],VAR,*mode)
                _,_,_,failed,F,_,_ = replay_chunk(t,imu,z,anchors,LEVER,A,B,b,t[0],VAR,*mode,FORWARD,0.)
                assert not failed
                out.append(dict(name=path.stem,sy=sy,draw=i,model=key,
                                carry=degrees(yaw(Y)-truth),error=degrees(yaw(F)-truth),
                                xy=np.linalg.norm(F[:2,4]-gt[-1,1:3])))
    print(path.stem, flush=True)
    return out


if __name__=='__main__':
    rng = np.random.default_rng(20261215)
    def tasks():
        for data in recordings():
            u = rng.normal(size=(8,9))
            yield data, np.vstack([np.zeros(9),u,-u])
    jobs = tasks()
    records = one(next(jobs))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for group in pool.map(one,jobs):
            records.extend(group)
    f = pd.DataFrame(records)
    base = pd.read_csv(OUT/'dynamic.csv')
    paired = f[f.draw==0].merge(base,on=['name','model','sy'])
    assert len(paired)==79*6
    np.testing.assert_allclose(paired.error_x,paired.error_y,atol=1e-6)
    f.to_csv(OUT/'sensitivity.csv',index=False,float_format='%.12g')
    g = f[f.draw>0].merge(pd.read_csv(OUT/'static.csv')[['name','rest']])
    g = g[g.rest]
    print(g.groupby(['sy','model'])[['error','carry','xy']].agg(lambda x:x.abs().mean()))
