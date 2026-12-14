"""Existing Gaussian model switch. No packet rejection and no Huber reweighting together."""
from evaluate import *

def gaussian(args):
    d0,t,row = args
    d = frame(d0,raw(d0),t)
    ref = reference(d)
    rows = []
    for k in range(N):
        out = dict(**meta(d0),offset=t,k=k,method='Gaussian')
        for group,arm in enumerate(['EE','GG']):
            s,g,_ = f.run(*initial(row,k),d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],
                          group,group,False,False,25,0,0)
            out.update({k+arm:v for k,v in score(ref,s,g).items()})
        rows.append(out)
    return rows

if __name__=='__main__':
    z = pd.concat([inputs(),tab('more_inputs')]).query('domain=="Myhal" and offset>0 and method=="Fresh"')
    jobs = [(r['name'],r['offset'],r) for r in z.to_dict('records')]
    rows = gaussian(jobs[0])
    with ThreadPoolExecutor(5) as pool:
        for i,q in enumerate(pool.map(gaussian,jobs[1:]),1):
            rows.extend(q)
            if i%10==0:
                print(i,len(jobs))
    a = save(rows,'gaussian')
    print(a.groupby('offset')[['capEE','capGG','JEE','JGG']].mean())
