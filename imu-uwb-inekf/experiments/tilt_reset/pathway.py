"""Exploratory time course on all original Myhal VQF short starts; compare matched replays."""
from evaluate import *

def path(job):
    name,offset,row,tilt = job
    d = frame(name,raw(name),offset)
    ref = reference(d)
    short = dict(d,U=d['U'][:250])
    rows = []
    for k in range(N):
        for arm in ['EE','EG','GG']:
            s,g,_ = solve(short,row,k,arm)
            angles = np.degrees(np.arccos(np.clip((s[:,6:9]*ref['R'][:251,2,:]).sum(1),-1.,1.)))
            yaw = abs(np.degrees(c.wrap(np.arctan2(s[:,3],s[:,0])-ref['yaw'][:251])))
            pos = np.linalg.norm(s[:,12:14]-ref['pos'][:251,:2],axis=1)
            prev_i = 0
            for i in [5,25,50,100,250]:
                n = d['idx'][i]-d['idx'][prev_i]
                seg = g[prev_i+1:i+1]
                valid = int(np.isfinite(angles[i]))
                rows.append(dict(**meta(name),offset=offset,k=k,arm=arm,startTilt=tilt,t=i*DT,valid=valid,
                            tilt=angles[i] if valid else 180.,yaw=yaw[i] if valid else 180.,
                            goodP=int(pos[i]<=.2),escaped=int(not valid or pos[i]>10.),
                            verticalSD=np.degrees(g[i,0]) if valid else np.nan,
                            unused=(n-seg[:,2].sum()+seg[:,4].sum())/max(n,1)))
                prev_i = i
    return rows

if __name__=='__main__':
    a = inputs().query('domain=="Myhal" and method=="Fresh" and offset>0')
    z = a.merge(tab('audit')[['name','offset','method','tilt']],on=['name','offset','method'])
    jobs = [(r['name'],r['offset'],r,r['tilt']) for r in z.to_dict('records')]
    result = path(jobs[0])
    with ThreadPoolExecutor(5) as pool:
        for items in pool.map(path,jobs[1:]):
            result.extend(items)
    p = pd.DataFrame(result)
    group = ['name','block','offset','startTilt','arm','t']
    q = save(p.groupby(group,as_index=False)[['tilt','yaw','goodP','escaped','verticalSD','unused','valid']].mean(),'pathway')
    print(q[q.startTilt>30].groupby(['arm','t'])[['tilt','yaw','goodP','escaped','unused']].mean().round(3))
