"""Retrospective prefixes for the two wins and two failures; no feedback to filtering."""
from profile_yaw import *
def one(d,sec):
    R,X=seed(d,sec)
    rows=[]
    for deg in range(-180,180,15):
        a=solve(d,spin(R,deg),X)
        rows.append(stats(d,*a,deg))
    return rows
if __name__=='__main__':
    rows=[]
    for name in ['T22','T42','T12','C1','B21']:
        d=data(name)
        with ThreadPoolExecutor(4) as pool:
            for group in pool.map(lambda t:one(d,t),[.5,2,5,10]):
                rows.extend(group)
                print(name,group[0]['sec'],round(np.ptp([a['cost'] for a in group]),4),
                       sum(not a['converged'] for a in group),flush=True)
    save(rows,'early')
