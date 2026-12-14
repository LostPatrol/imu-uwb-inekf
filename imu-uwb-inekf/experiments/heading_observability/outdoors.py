"""Position-only transfer on QDrone. This site family has been used by older studies."""
from pathlib import Path
import json, sys
from observational_trials import ROOT, OUT, np, pd, initialize, estimate, lock, run
from opportunity import BASE, GUARD, SPEED, ALWAYS, RECOVER

ADAPTER = ROOT.parent/'strong_recovery'/'external_twr'
sys.path.insert(0,str(ADAPTER))
from qdrone import raw_packets, prism_truth, truth_at, inventory
DATA = Path('E:/datasets/qdrone-benchmark')
SURVEY = json.loads((ADAPTER/'data_provenance/qdrone_anchors_final.json').read_text())
METHODS = {'Base':(BASE,1),'Guard':(GUARD,1),'Speed':(SPEED,1)}
CONTROLS = {'Unconditional':(SPEED|ALWAYS,1),'ESKF':(BASE,0),'Physical':(SPEED,0)}


def windows(entry,models=None,estimator=estimate):
    if models is None:
        models = METHODS
    site,name = entry.site,entry.name
    keys = dict(site=site,record=name)
    imu,z,_ = raw_packets(Path(entry.raw_path))
    imu = imu[np.unique(imu[:,0],return_index=True)[1]]
    z = z[np.argsort(z[:,0],kind='stable')]
    z[:,1] -= 100
    anchors = np.array([SURVEY[site][str(i)] for i in range(100,104)])
    acc = np.median(np.linalg.norm(imu[imu[:,0]<=imu[0,0]+1.5,4:7],axis=1))
    if not 4.905<acc<14.715:
        return [dict(**keys,status='gravity',acc=acc)]
    if not isinstance(entry.truth_path,str):
        return [dict(**keys,status='no_ref',acc=acc)]
    g,_ = prism_truth(Path(entry.truth_path))
    ans = []
    t = np.arange(3000)/100
    for zero in np.arange(0,imu[-1,0]-.01,30):
        if imu[0,0]>zero or imu[-1,0]<zero+t[-1]:
            continue
        y = z[(z[:,0]>=zero)&(z[:,0]<zero+30)].copy()
        y[:,0] -= zero
        n = len(np.unique(y[y[:,0]<=.6,1]))
        tags = dict(**keys,acc=acc,start=zero,anchors=n)
        if n<3:
            ans.append(dict(**tags,status='prefix'))
            continue
        idx = np.searchsorted(imu[:,0],zero+t,side='right')-1
        u = np.c_[imu[idx,4:7]/9.81,np.degrees(imu[idx,1:4])]
        s = t,u,y,anchors,np.zeros(3)
        state = initialize(s)
        paths = {key:estimator(s,state,.15,method=value,kind=kind)[0] for key,(value,kind) in models.items()}
        grid = np.arange(100,600)/20
        xyz,mask = truth_at(zero+grid,g)
        for key,path in paths.items():
            v = path[path[:,0]>=5.]
            np.testing.assert_allclose(v[:,0],grid)
            d = np.linalg.norm(v[mask,1:3]-xyz[mask,:2],axis=1)
            ans.append(dict(**tags,method=key,status='scored' if mask.mean()>=.95 else 'partial',
                            coverage=mask.mean(),weak=np.mean(v[:,21]<.5),
                            xy=np.sqrt(np.mean(d*d)) if mask.any() else np.nan,
                            xy_ok=np.sum(d<=.2)/len(grid)))
    return ans or [dict(**keys,status='short')]


if __name__=='__main__':
    lock()
    stem = 'qdrone'
    if 'controls' in sys.argv:
        METHODS = CONTROLS
        stem += '_controls'
    if 'recover' in sys.argv:
        METHODS = {'Recover':(RECOVER,1)}
        stem += '_online'
    rows = pd.DataFrame(inventory(DATA))
    results = run(rows,windows,workers=4)
    data = pd.DataFrame([r for seq in results for r in seq]).sort_values(['record','start','method'])
    data.to_csv(OUT/(stem+'.csv'),index=False,float_format='%.11g')
    print(data.groupby(['site','status']).record.nunique())
    print(data.query('status=="scored"').groupby(['site','method']).agg(
        n=('xy','size'),median=('xy','median'),fail=('xy',lambda s:(s>1).sum()),Jpos=('xy_ok','mean')))
