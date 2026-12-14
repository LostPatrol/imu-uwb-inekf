"""Recover competing yaw diagnostics from the unaltered banks for paired future scores."""
from scipy.special import softmax
from observational_trials import *
from frozen_panel import previous_wide, BANK
from opportunity import resolve,combine

def diagnostics(r):
    wide = previous_wide(r.file)
    w = softmax(-wide[:,:,19],axis=0)
    if r.restart:
        narrow = np.load(BANK/(r.file+'_live.npy'))
        bank = np.concatenate([narrow[None],wide])
        path,info = resolve(bank,r.spread)
        p = info['mass']
        w = np.vstack([p,w*(1.-p)])
    else:
        bank = wide
        path = combine(wide,'soft')
    delta = frozen.wrap(frozen.heading(bank)-frozen.heading(path))
    spread = np.sqrt((w*delta**2).sum(0))
    sigma = np.sqrt((w*bank[:,:,20]).sum(0))
    output = []
    for t in range(5,29,2):
        j = np.searchsorted(path[:,0],t+1.e-8)-1
        output.append(dict(file=r.file,t=t,within=sigma[j],between=spread[j],
                           total=np.hypot(sigma[j],spread[j])))
    return output

if __name__=='__main__':
    lock()
    out = pd.DataFrame([d for r in legacy().itertuples() for d in diagnostics(r)])
    out.to_csv(OUT/'yaw_uncertainty.csv',index=False,float_format='%.11g')
