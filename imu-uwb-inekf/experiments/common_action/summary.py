"""Summaries at a 1 Hz readout. Resample complete units, preserving paired arms."""
import sys
from bank import OUT, CACHE, np, pd, ARMS
from align import MODES
from scipy.stats import rankdata

KEY = ['source','start','arm','case']
IDS = ['unit','name']
TIMES = {50:'past05',100:'past1',200:'past2',-100:'lag05',-200:'lag1'}


def archive():
    a = pd.read_pickle(CACHE/'scored.pkl')
    b = pd.read_pickle(CACHE/'blocks.pkl')
    a['case'] = a.length.map(TIMES)
    assert not b.D_empty.any()
    c = pd.read_pickle(CACHE/'coupling.pkl')
    a = a.merge(c.assign(length=100),on=['arm','name','t','length'],how='left',validate='one_to_one')
    feat = ['nis','spread','std','velocity','allerr','ga','angle','zrms','qrms','torque','bound','defect','first']
    data = KEY+IDS+['t','h','win','base_sq','base_J']
    for m in MODES:
        data += [m]+[m+'_'+x for x in ['sq','J','move','ok','rem','gain','target','directJ']]
    df = pd.concat([a,b],ignore_index=True)[data+feat]
    assert not df.duplicated(KEY+IDS+['t']).any()
    df.to_csv(OUT/'panel.csv.gz',index=False,float_format='%.11g',compression={'method':'gzip','mtime':0})


def table(data,n):
    pd.DataFrame(data).to_csv(OUT/(n+'.csv'),index=False,float_format='%.10g')


def diagnostic(d,tag):
    rows = []
    for limit in (.1,.2,.3):
        y = d.h.to_numpy()>limit
        for name in ['spread','std','nis','velocity',*MODES]:
            score = d[name].to_numpy()
            if np.isnan(score).all():
                continue
            assert np.isfinite(score).all()
            score = np.where(score<=1.e-6,0.,score)
            auc = ap = np.nan
            if 0<y.sum()<len(y):
                rank = rankdata(score)
                auc = (rank[y].mean()-(y.sum()+1)/2)/(len(y)-y.sum())
                order = np.argsort(-score)
                end = np.flatnonzero(np.r_[np.diff(score[order])!=0,True])
                tp = np.cumsum(y[order])[end]
                ap = np.sum(np.diff(np.r_[0,tp])*tp/(end+1))/y.sum()
            rows.append(dict(tag,limit=limit,n=len(y),events=y.sum(),signal=name,auc=auc,AP=ap))
    return rows


def analysis():
    df = pd.read_csv(OUT/'panel.csv.gz')
    diag,performance,counts,paired,coupling = [],[],[],[],[]
    metric = ['base_sq','base_J']+[m+'_'+z for m in MODES for z in ['sq','J','target','directJ','gain']]
    z = df.groupby(KEY+IDS)[metric].mean()
    rms = [k for k in metric if k.endswith(('_sq','_target'))]
    z[rms] = np.sqrt(z[rms])
    u = z.groupby(KEY+['unit']).mean().reset_index()
    rng = np.random.default_rng(151226)
    for key,d in df.groupby(KEY):
        tag = dict(zip(KEY,key))
        diag.extend(diagnostic(d,tag))
        if tag['case']=='past1':
            for label,subset in [('all',d),('common',d[d.h>.2])]:
                out = dict(tag,subset=label,n=len(subset))
                for name in ['zrms','qrms','first','torque','bound','ga']:
                    out[name+'50'] = subset[name].median()
                    out[name+'95'] = subset[name].quantile(.95)
                out.update(defect=subset.defect.max(),lt1mm=(subset.ga<.001).sum())
                coupling.append(out)
        for m in MODES:
            common = d.h>.2
            rem = d[m+'_rem']>.5
            move = d[m+'_move']>.5
            ok = (d[m+'_ok']>.5)&move
            counts.append(dict(tag,method=m,n=len(d),miss=(d.win>.2).sum(),allbad=(d.allerr>.2).sum() if d.allerr.notna().all() else np.nan,
                               common=common.sum(),move=move.sum(),ok=ok.sum(),rescued=(common&~rem).sum(),
                               created=(~common&rem).sum(),remaining=rem.sum(),moveOnCommon=(common&move).sum(),
                               okOnCommon=(common&ok).sum(),failOnCommon=(common&move&~ok).sum()))
    for key,block in u.groupby(['source','start','case']):
        tag = dict(zip(['source','start','case'],key))
        banks = {arm:block[block.arm==arm].set_index('unit').sort_index() for arm in ARMS}
        assert banks['GG'].index.equals(banks['EE'].index)
        n = len(banks['GG'])
        ix = rng.integers(n,size=(10000,n))
        for arm,p in banks.items():
            for m in ('base',*MODES):
                performance.append(dict(tag,arm=arm,method=m,n=n,rmse=p[m+'_sq'].mean(),J=p[m+'_J'].mean(),
                                        direct=p[m+'_target'].mean() if m!='base' else np.nan,
                                        directJ=p[m+'_directJ'].mean() if m!='base' else np.nan,
                                        minGain=p[m+'_gain'].mean() if m!='base' else 0.))
                refs = [(arm,'base')] if m!='base' else []
                if m=='G':
                    refs += [(arm,'A'),(arm,'D'),(arm,'W')]
                if arm=='GG':
                    refs.append(('EE',m))
                for bank,ref in refs:
                    for met in ['sq','J']:
                        x = (p[m+'_'+met]-banks[bank][ref+'_'+met]).to_numpy()
                        low,high = np.quantile(x[ix].mean(1),[.025,.975])
                        paired.append(dict(tag,arm=arm,method=m,refarm=bank,ref=ref,metric=('rmse' if met=='sq' else 'J'),
                                           n=n,wins=(x<0 if met=='sq' else x>0).sum(),delta=x.mean(),low=low,high=high))
    for collection,name in [(diag,'detection'),(performance,'performance'),(counts,'counts'),
                            (paired,'paired'),(coupling,'coupling')]:
        table(collection,name)


if __name__=='__main__':
    if '--archive' in sys.argv:
        archive()
    analysis()
