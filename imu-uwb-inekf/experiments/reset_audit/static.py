"""Fixed-pose diagnostic on unmodified, chronologically ordered UTIL measurements."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import roots_hermitenorm, softmax

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence"
OUT.mkdir(exist_ok=True)
DATA = Path('E:/datasets/dataset/flight-dataset')
VAR = .13
LEVER = np.array([-.01245, .00127, .0908])
STD = np.array([.01, .01, 1., .01, .01, .01, .1, .1, .1, *([.0001]*3), *([.000001]*3)])


def author():
    src = HERE.parents[2]/'imu-uwb-inekf - backup/scripts/estimation/inekf.py'
    spec = importlib.util.spec_from_file_location('oursland', src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def yaw(X):
    return np.arctan2(X[1, 0], X[0, 0])


def degrees(value):
    return np.degrees(np.angle(np.exp(1j*value)))


def bayes(p, lever, z, anchors, order):
    """Integrate over tag position q, then marginalize yaw with a wrapped N(0,1).

    Shift and scale a 3D Gauss-Hermite rule with a local least squares proposal.
    The proposal density is divided out. No linearization of the likelihood.
    """
    a, b = z[:, 1:3].astype(int).T
    def residual(q):
        d = np.linalg.norm(anchors-q, axis=1)
        return np.r_[(d[b]-d[a]-z[:, 3])/np.sqrt(VAR), (q-p-lever)/.1]
    res = least_squares(residual, p+lever)
    L = np.linalg.cholesky(np.linalg.inv(res.jac.T@res.jac))
    u, w = roots_hermitenorm(order)
    grid = np.array(np.meshgrid(u,u,u)).reshape(3,-1).T
    logw = np.log(np.array(np.meshgrid(w,w,w)).reshape(3,-1)).sum(axis=0)
    q = grid@L.T + res.x
    d = np.linalg.norm(q[:,None,:]-anchors, axis=2)
    # Repeated directed pairs are sufficient statistics for this likelihood.
    key, ii = np.unique(np.stack([a,b],axis=1), axis=0, return_inverse=True)
    n = np.bincount(ii)
    mean = np.bincount(ii, weights=z[:,3])/n
    errors = d[:,key[:,1]] - d[:,key[:,0]] - mean
    logw += .5*(np.sum(grid**2, axis=1) - (errors**2)@n/VAR)
    t = np.arange(8*order)*2*np.pi/(8*order) - np.pi
    shift = Rotation.from_euler('z', t[:, None]).apply(lever)
    wrapped = np.exp(-.5*(t[:, None]+2*np.pi*np.arange(-3,4))**2).sum(axis=1)
    lw = logw[:,None] - .5*np.sum(((q-p)[:,None,:]-shift)**2,axis=2)/.01
    mass = softmax(lw+np.log(wrapped)).sum(axis=0)
    return np.degrees(np.angle(mass@np.exp(1j*t)))


def original(mod, df, radio, anchors, start):
    """Replay author's event timing, including main.py's fixed directed-pair selector."""
    acc = df[['t_acc','acc_x','acc_y','acc_z']].dropna().to_numpy()
    gyr = df[['t_gyro','gyro_x','gyro_y','gyro_z']].dropna().to_numpy()
    imu = np.column_stack([acc, *[np.interp(acc[:,0], gyr[:,0], g) for g in gyr[:,1:].T]])
    keep = (radio[:,2]-radio[:,1])%8 == 1
    packets = radio[keep]
    gt = df.filter(regex='^t_pose$|^pose_').dropna().to_numpy()
    X = np.eye(5)
    X[:3,4] = gt[gt[:,0] > start, 1:4][0]
    X[:3,:3] = mod.SO3_exp(mod.SO3_log(Rotation.from_quat(gt[0,4:]).as_matrix()))
    kf = mod.InEKF(X, np.diag(STD**2), np.zeros(6))
    kf.w_tdoa = np.array([np.sqrt(VAR)])
    accmap = {i[0]:i[1:] for i in imu if i[0] <= start+.51}
    zmap = {z[0]:z[1:] for z in packets}
    ticks = sorted(set(accmap)|set(zmap))
    prev = 0.
    count = 0
    for t, next_t in zip(ticks, ticks[1:]):
        if t > start+.5:
            break
        if t in accmap:
            kf.predict(accmap[t], next_t-start-prev)
            prev = next_t-start
        if t in zmap:
            kf.correct(zmap[t], anchors)
            count += 1
    return dict(native=degrees(yaw(kf.X)-yaw(X)), native_n=count, native_rej=kf.rej_cnt)


def study():
    sys.path.insert(0, str(HERE.parent/'heading_transfer'))
    from protocol import m
    from absolute import epoch
    mod = author()
    results = []
    for path in sorted((DATA/'csv-data').rglob('*.csv')):
        df = pd.read_csv(path, nrows=2000)
        gt = df.filter(regex='^t_pose$|^pose_').dropna().to_numpy()
        raw = df[['t_tdoa','idA','idB','tdoa_meas']].dropna().to_numpy()
        start = min(gt[0,0], raw[0,0], df.t_acc.iloc[0])
        assert min(gt[-1,0], raw[-1,0], df.t_acc.max(), df.t_gyro.max()) > start+.51
        gt = gt[gt[:,0] <= start+.5]
        z = raw[raw[:,0] <= start+.5]
        assert np.all(np.diff(z[:,0]) > 0)
        anchors = np.load(DATA/'survey-results'/('anchor_'+path.parent.name+'.npz'))['an_pos']
        rot = Rotation.from_quat(gt[:,4:])
        dist = np.linalg.norm(gt[:,1:4]-gt[0,1:4],axis=1).max()
        angle = np.degrees((rot[0].inv()*rot).magnitude()).max()
        row = dict(name=path.stem, n=len(z), pos_span=dist, rot_span=angle,
                   rest=dist<=.01 and angle<=1., truth_yaw=degrees(
                       rot[-1].as_euler('xyz')[2]-rot[0].as_euler('xyz')[2]))
        row.update(original(mod, df, z, anchors, start))
        X = np.eye(5)
        X[:3,:3] = rot[0].as_matrix()
        X[:3,4] = gt[0,1:4]
        for order in (7,11):
            row['ref'+str(order)] = bayes(X[:3,4], rot[0].apply(LEVER), z, anchors, order)
        physical = np.zeros((15,15))
        axis = X[2,:3]
        physical[:3,:3] = np.outer(axis,axis)
        physical[6:9,6:9] = .01*np.eye(3)
        T = m.k.mapping(X)
        for tag,arm in [('zero',np.zeros(3)),('real',LEVER)]:
            for method, size, mode in [('EE',1,0),('GG',1,1),('batch',len(z),1)]:
                Y, S, bias = X, T@physical@T.T, np.zeros(6)
                accepted = 0
                for i in range(0,len(z),size):
                    Y,S,bias,k,_ = epoch(Y,S,bias,z[i:i+size],anchors,arm,z[i,0],VAR,mode,mode)
                    accepted += k
                key = tag+'_'+method
                row[key] = degrees(yaw(Y)-yaw(X))
                row[key+'_var'] = S[2,2]
                row[key+'_rej'] = len(z)-accepted
        results.append(row)
        if len(results)%10 == 0:
            print(len(results),path.stem,flush=True)
    t = pd.DataFrame(results)
    t.to_csv(OUT/'static.csv', index=False)
    assert len(t) == 79
    print(t.rest.sum(), 'near stationary', abs(t.ref11-t.ref7).max(), 'quadrature difference')
    print(t[t.rest][['native','truth_yaw','ref11','zero_EE','zero_GG','zero_batch',
                      'real_EE','real_GG','real_batch']].abs().quantile([.5,.95,1]).to_string())


if __name__ == '__main__':
    study()
