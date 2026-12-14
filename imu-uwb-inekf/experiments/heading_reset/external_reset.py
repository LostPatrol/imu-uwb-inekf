"""Same QDrone position-only adapter and cohort, without access to its prism truth."""
from validation_reset import *
from outdoors import inventory,windows,DATA

def estimator(s,state,sd,method,kind):
    # The outdoor adapter gives no cue. No geometry score is computed in the reset study.
    path,bank = estimate(s,state,sd,method=method,kind=kind,tau=0.,runner=trace)
    assert np.isfinite(bank).all()
    return path,bank

def process(entry):
    rows = windows(entry,{PRIMARY:(MODES[PRIMARY],0)},estimator)
    for row in rows:
        row.pop('weak',None)
    return rows

if __name__=='__main__':
    lock()
    result = run(pd.DataFrame(inventory(DATA)),process,workers=4)
    d = pd.DataFrame([r for seq in result for r in seq]).sort_values(['record','start'])
    d.to_csv(OUT/'outdoor.csv',index=False,float_format='%.12g')
    scored = d.query('status=="scored"')
    assert len(scored)==74
    print(scored.groupby('site').xy.agg(['mean','median','max']))
