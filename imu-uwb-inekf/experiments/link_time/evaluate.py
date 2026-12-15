"""Paired natural-start outcomes and common translations. References only used here."""
import sys
from dataflow import ARMS, JOBS, OUT, CACHE, np, pd, njit, read, gap, norm
from network import get


@njit(cache=True)
def projections(old,new,winner,ref):
    n = len(winner)
    data = np.empty((n,10))
    for j in range(n):
        p = old[:,j,:2].copy()
        q = new[:,j,:2].copy()
        x = ref[j]
        target = q[winner[j]]
        z = gap(p,target)
        true = gap(p,x)
        hz = gap(p,x-z)
        hy = gap(q,x)
        lift = (x-p)@z
        e = 2.*lift.min()-z@z
        data[j,0] = np.sqrt(true@true)
        data[j,1] = np.sqrt(hy@hy)
        data[j,2] = np.sqrt(hz@hz)
        data[j,3] = np.sqrt(z@z)
        data[j,4] = e
        data[j,5] = np.min(lift)
        data[j,6] = np.max(np.sqrt(((p-p.sum(axis=0)/len(p))**2).sum(axis=1)))
        data[j,7] = np.max(np.sqrt(((q-q.sum(axis=0)/len(q))**2).sum(axis=1)))
        data[j,8] = true@z
        data[j,9] = np.sqrt(((p[winner[j]]+z-x)**2).sum())
    return data


def metrics(ref,base,new):
    idx = np.arange(len(ref.k))
    old = base[:,:,4].argmin(axis=0)
    win = new[:,:,4].argmin(axis=0)
    s = base[old,idx]
    y = new[win,idx]
    # hold original branch label fixed when asking for a common correction
    values = projections(base,new,old,ref.p)
    ans = dict(zip('h0 h hz step gain support spread0 spread dot xyproj'.split(),values.T))
    ans.update(xy=norm(y[:,:2]-ref.p),fixed=norm(new[old,idx,:2]-ref.p),
               xy0=norm(s[:,:2]-ref.p),std=s[:,5],switch=old!=win)
    for suffix,path in [('',y),('0',s)]:
        ans['yaw'+suffix] = abs(np.degrees(np.angle(np.exp(1j*(path[:,3]-ref.yaw)))))
        ans['J'+suffix] = (ans['yaw'+suffix]<=15)&(ans['xy'+suffix]<=.2)
    lo = np.maximum(0,idx-20)
    delta = s-base[old,lo]
    ans['dev'] = delta[:,6]/np.maximum(1,delta[:,7])
    ans['supportOK'] = ans['support']>1.e-10
    ans['improved'] = ans['gain']>1.e-10
    ans['move'] = ans['step']>1.e-6
    ans['baseBad'] = ans['h0']>.2
    ans['bad'] = ans['h']>.2
    ans['rescue'] = ans['baseBad']&~ans['bad']
    ans['create'] = ~ans['baseBad']&ans['bad']
    ans['after'] = ans['hz']>.2
    ans['prior'] = ans['h0']**2
    ans['step2'] = ans['step']**2
    ans['prob10'] = ans['h']>.1
    ans['prob30'] = ans['h']>.3
    ans['hit0'] = ans['baseBad']&ans['improved']
    ans['move0'] = ans['baseBad']&ans['move']
    return ans


def label(d):
    if d.source!='UTIL':
        return d.source
    return 'TDoA2' if 'tdoa2' in d.name else 'TDoA3'


def gather(i,specs):
    d = read(i)
    ref = read(i,'ref')
    base = read(i,'B')
    byfile,details = [],[]
    for spec in specs:
        data = get(i,d,spec)
        for arm in ARMS:
            old,new = getattr(base,arm),getattr(data,arm)
            z = metrics(ref,old,new)
            if spec=='B':
                assert np.max(abs(z['gain']))<1.e-10 and np.max(abs(z['step']))<1.e-9
            for start,mask in [(5,ref.k<2940),(30,ref.k>=2940)]:
                if not mask.any():
                    continue
                keep = mask&ref.ok
                key = dict(source=d.source,protocol=label(d),unit=d.unit,name=d.name,start=start,
                           arm=arm,method=spec)
                for hz,every in [(20,1),(1,20)]:
                    ix = keep&(np.arange(len(mask))%every==0)
                    rec = dict(key,hz=hz,n=ix.sum())
                    for k,v in z.items():
                        if k in ['xy','fixed','xy0','xyproj','yaw','yaw0','h','h0','hz']:
                            rec['rms_'+k] = np.sqrt(np.mean(v[ix]**2))
                        elif k not in ['dev','std']:
                            rec[k] = v[ix].mean()
                    byfile.append(rec)
                if spec!='B':
                    subset = ['h0','h','hz','step','gain','spread0','std','dev','dot','xy0','xy','xyproj']
                    details.append(dict(key,values=np.stack([z[k][keep] for k in subset],axis=1)))
    return byfile,details


def save(specs):
    files,ticks,values = [],[],[]
    for i in range(len(JOBS)):
        rows,parts = gather(i,specs)
        files.extend(rows)
        for part in parts:
            arr = part.pop('values')
            ticks.append(dict(part,n=len(arr)))
            values.append(arr)
    name = '_'.join(specs)
    pd.DataFrame(files).to_csv(OUT/f'records_{name}.csv',index=False,float_format='%.12g')
    pd.DataFrame(ticks).to_csv(CACHE/f'index_{name}.csv',index=False)
    np.save(CACHE/f'values_{name}.npy',np.concatenate(values))
    t = pd.DataFrame(files).query('start==5 and hz==20')
    k = ['rms_xy','rms_h','J','bad','gain','spread']
    print(t.groupby(['arm','method','protocol','unit'])[k].mean().groupby(
        ['arm','method','protocol']).mean().round(5).to_string())


if __name__=='__main__':
    save(sys.argv[1:] or ['B','G','L','W'])
