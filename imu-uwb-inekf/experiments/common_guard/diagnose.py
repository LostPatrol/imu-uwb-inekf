"""Aggregate model error, fault coverage and leave-one-unit effects from archived data."""
from policy import OUT,load,np,pd,ARMS,norm


def summarize():
    m,d = load()
    residuals = pd.read_csv(OUT/'residuals.csv')
    x = m.merge(residuals,on=['record','t'],validate='1:1')
    s = np.load(OUT/'sensitivity.npy')
    x['width'] = np.sqrt(s[:,0]+s[:,3])
    x['inflation'] = np.sqrt((s[:,4]+s[:,7])/(s[:,0]+s[:,3]))
    x['remainder'] = s[:,8]
    x['joint_delta'] = x.shared_loss-x.split_loss
    fields = ['packets','bg','ba','tail','bad','link_peak','range_effect','inertial','inertial_fit',
              'width','inflation','remainder','joint_delta']
    out = x.groupby('source')[fields].median()
    out['n'] = x.groupby('source').size()
    out['usable'] = x.groupby('source').inertial.count()
    out.to_csv(OUT/'physics.csv',float_format='%.10g')
    # Count different failure modes. Evaluate the held action on the reference at decision time.
    events = pd.read_csv(OUT/'disks.csv')
    rows = []
    for (arm,label),table in events.groupby(['arm','variant']):
        for gate in (False,True):
            part = table[table.budget>1.e-8]
            if gate:
                part = part[d[arm+'_gate'][part.row]>np.log(1200.)]
            part = part[d['valid'][part.row,0]]
            rel = d[arm+'_rel'][part.row,0]
            h = d[arm+'_h'][part.row,0]
            delta = part[['sx','sy']].to_numpy()
            after = norm(rel-delta[:,None,:]).max(1)
            covered = (part.required<=.5*part.budget).to_numpy()
            assert ((h[covered]>.2)&(after[covered]<=.2+1.e-7)).all()
            rows.append(dict(arm=arm,variant=label,gate=gate,screen=len(table),act=len(part),
                             hit=(h>.2).sum(),covered=covered.sum(),within=(after<=.2).sum(),
                             success=((after<=.2)&(h>.2)).sum()))
    pd.DataFrame(rows).to_csv(OUT/'feasible.csv',index=False)
    records = pd.read_csv(OUT/'records.csv.gz')
    keep = records[records['mode'].isin(['shared','info','info_gate','prediction','motion','disk_gate'])]
    unit = keep.groupby(['arm','mode','source','unit'])[['act','risk','hit','safe','worse',
                    'now_after','now_hbad','hold_fix','hold_harm']].sum().reset_index()
    tables = []
    for (arm,name),part in unit.groupby(['arm','mode']):
        x = part.iloc[:,4:]
        rest = x.sum(axis=0)-x
        tables.append(part.iloc[:,:4].join(rest))
    pd.concat(tables).to_csv(OUT/'omit.csv',index=False)


if __name__=='__main__':
    summarize()
