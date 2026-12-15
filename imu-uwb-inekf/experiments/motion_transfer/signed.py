"""Matched one-update test at real single-anchor packets. Offline, no scoring reference."""
from inputs import OUT, np, pd
from transport import retract, orbit, njit, cross


@njit(cache=True)
def effects(R,x,inc,C,anchor):
    # Start both finite retractions from an identical matched physical correction.
    n = orbit(x,anchor,0.)[:15,0].copy()
    precision = np.linalg.inv(C[:15,:15].copy())
    u = precision@n
    scale = n@u
    out = np.empty(10)
    for group in (0,1):
        _,w,L = retract(R,x,inc,group)
        m = orbit(w,anchor,0.)[:15,0].copy()
        diff = np.linalg.solve(L[:15,:15].copy(),m)-n
        first = np.zeros(15)
        first[:3] = -.5*cross(inc[:3])@n[:3]
        for i in (3,6):
            first[i:i+3] = cross(n[:3])@inc[i:i+3]
            if group:
                first[i:i+3] = .5*(first[i:i+3]-cross(inc[:3])@n[i:i+3])
        out[5*group] = 2*(first@u)/scale
        out[5*group+1] = (2*(first@u)+first@precision@first)/scale
        out[5*group+2] = (2*(diff@u)+diff@precision@diff)/scale
        out[5*group+3] = np.linalg.norm(diff-first)
        out[5*group+4] = np.linalg.norm(diff)
    return out


def summarize():
    df = pd.read_csv(OUT/'matched.csv')
    rows = []
    for name,group in [('all',df),('suffix48',df[df.t.between(133.75,147.26)])]:
        for base,d in group.groupby('arm'):
            for tgt in ['E','G']:
                exact = d[tgt+'exact'].to_numpy()
                mask = abs(exact)>1.e-8
                for pred in ['linear','quadratic']:
                    y = d[tgt+pred].to_numpy()
                    rows.append(dict(sample=name,base=base,target=tgt,approx=pred,n=len(y),
                                     eligible=mask.sum(),pos=(exact>1.e-8).sum(),
                                     accuracy=np.mean(y[mask]*exact[mask]>0),
                                     median_abs=np.median(abs(exact)),mae=np.mean(abs(y-exact)),
                                     opposite=np.mean(d.Eexact*d.Gexact<0),
                                     smaller_G=np.mean(abs(d.Gexact)<abs(d.Eexact))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/'signs.csv',index=False,float_format='%.10g')
    print(out[['sample','base','target','approx','n','accuracy','opposite','smaller_G']].round(3).to_string(index=False))


if __name__=='__main__':
    summarize()
