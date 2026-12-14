"""Read-only control with the archived author's InEKF, not a replacement estimator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent/'split_handoff'/'oursland'))
import native_schedule as native
from native_schedule import np, pd, ours

E = HERE/'evidence'
SHA = '97142a58a203b100fc539c2581024516fa585efe3329f9fb13af8b19f58045b0'


def run(job):
    layout,yaw,frame = job
    name = f'const{layout}-trial4-tdoa2' if isinstance(layout,int) else layout
    data = native.load_raw(name,True)
    truth = data.pop('truth')
    state = np.eye(5)
    original = data['original_rotation']
    state[:3,:3] = ours.author.SO3_exp(ours.author.SO3_log(original)+[0.,0.,np.radians(yaw)])
    state[:3,4] = data['original_position']
    offset = np.degrees(np.angle(np.exp(1j*(np.arctan2(state[1,0],state[0,0])-
                                               np.arctan2(original[1,0],original[0,0])))))
    S = np.diag([-1.,-1.,1.]) if frame==180 else np.eye(3)
    D = np.eye(15)
    D[:9,:9] = np.kron(np.eye(3),S)
    state[:3,:] = S@state[:3,:]
    data['anchors'] = data['anchors']@S.T
    P = D@native.ORIGINAL_P@D.T
    np.testing.assert_array_equal(P,native.ORIGINAL_P)
    rows,info = native.replay(data,state,P,np.zeros(6),data['origin'],'author',None,True)
    assert not info['failed'],info
    rows[:,1:4] = rows[:,1:4]@S
    rows[:,4:7] = rows[:,4:7]@S
    rows[:,7:16] = (S.T@rows[:,7:16].reshape(-1,3,3)).reshape(-1,9)
    t = data['common_origin']
    score = ours.util.score_rows(truth,rows,t+5.,t+44.95)
    print(name,yaw,frame,round(info['runtime_seconds'],2),round(score['yaw_rmse_deg'],3),flush=True)
    return dict(name=name,log_offset=yaw,physical_yaw=offset,frame=frame,
                **{k:info[k] for k in ('accepted_radio','rejected_radio','predict_calls')},**score)


if __name__=='__main__':
    assert ours.digest(ours.AUTHOR)==SHA
    E.mkdir(exist_ok=True)
    manual = sys.argv[1:] == ['--manual']
    names = [f'const4-trial7-tdoa2-manual{i}' for i in range(1,4)] if manual else [1,2]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run,product(names,[0,180],[0,180])))
    assert ours.digest(ours.AUTHOR)==SHA
    path = 'author_manual.csv' if manual else 'author_pair.csv'
    pd.DataFrame(results).to_csv(E/path,index=False,float_format='%.12g')
