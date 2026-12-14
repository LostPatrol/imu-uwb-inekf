"""Offline summaries. No trajectory cache or estimator import is required."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

HOME = Path(__file__).resolve().parent
E = HOME/'evidence'
LEVEL = ['dataset','unit']
RAW = ['stop','labeled','yaw_bad','yaw_other','yaw_none','yaw_rescue','xy_bad',
       'joint_bad','joint_other','joint_none','joint_rescue','joint_gain','strict_bad',
       'changed','now_bad','lose','gain','flip_loss','same_loss','ever_flip',
       'hard_loss','hard_gain','hard_yaw_loss','hard_loss_now_bad','hard_loss_pass']
VALUE = RAW+['work','full','net','stop_time','stopped_mass','net_yaw','net_hard','net_yaw_hard']


def events():
    x = pd.read_csv(E/'events.csv')
    assert x.groupby(['bank','file','rule']).size().eq(1).all()
    for stem in ['yaw','joint']:
        x[stem+'_other'] = x[stem+'_bad']*x[stem+'_any']
        x[stem+'_none'] = x[stem+'_bad']*(1-x[stem+'_any'])
        x[stem+'_rescue'] = x[stem+'_bad']*x[stem+'_mix']
        x[stem+'_gain'] = (1-x[stem+'_bad'])*(1-x[stem+'_mix'])
    x['now_bad'] = (x.yaw_deg>15).astype(int).where(x.labeled==1)
    x['lose'] = (x.net<0).astype(int)
    x['gain'] = (x.net>0).astype(int)
    x['flip_loss'] = x.lose*x.changed
    x['same_loss'] = x.lose*(1-x.changed)
    x['hard_loss'] = (x.net_hard<0).astype(int)
    x['hard_gain'] = (x.net_hard>0).astype(int)
    x['hard_yaw_loss'] = (x.net_yaw_hard<0).astype(int)
    x['hard_loss_now_bad'] = x.hard_loss*x.now_bad
    x['hard_loss_pass'] = x.hard_loss*(1-x.joint_bad)
    assert (x.loc[x.ever_flip==0,'net_hard']==0).all()
    x['stop_time'] = x['at']
    x['stopped_mass'] = 1-x.peak
    x[VALUE] = x[VALUE].fillna(0)
    assert (x['stop']>=x.labeled).all()
    assert (x.yaw_other+x.yaw_none==x.yaw_bad).all()
    assert (x.joint_other+x.joint_none==x.joint_bad).all()
    assert (x.lose==x.flip_loss+x.same_loss).all()
    x = x.sort_values(['start','file'])
    x['first'] = ~x.duplicated(['bank','panel','rule',*LEVEL])
    return x


def ratio(a,b):
    return a/b if b else np.nan


def aggregate(d,macro):
    v = d.groupby(LEVEL)[VALUE].mean().groupby(level=0).mean().mean() if macro else d[VALUE].mean()
    result = dict(coverage=v.stop,time=ratio(v.stop_time,v.stop),work=v.work,
                  dJ=v.net,J=v.full+v.net,change=ratio(v.changed,v.stop),
                  dJ_hard=v.net_hard,dYaw_hard=v.net_yaw_hard,dYaw=v.net_yaw,
                  mean_discarded_mass=ratio(v.stopped_mass,v.stop))
    for k in ['yaw_bad','yaw_other','joint_bad','joint_other','joint_rescue','strict_bad']:
        result[k+'_rate'] = ratio(v[k],v.labeled)
    return result


def paired_interval(d):
    # Descriptive paired recording bootstrap, conditional on the five observed sources.
    rng = np.random.default_rng(20261215)
    v = d.groupby(LEVEL).net.mean()
    sample = np.mean([rng.choice(g.values,size=(20000,len(g))).mean(1)
                      for _,g in v.groupby(level=0)],axis=0)
    return np.quantile(sample,[.025,.975])


def build():
    v = events()
    counts,marginals = [],[]
    def append(d,meta):
        ident = dict(**meta,windows=len(d),units=d.groupby(LEVEL).ngroups)
        counts.append(dict(**ident,**d[RAW].sum().astype(int).to_dict(),
                           mean_time=d['at'].mean(),worst=d.net.min(),best=d.net.max(),
                           median_time=d['at'].median(),**{f'raw_{k}':r for k,r in aggregate(d,False).items()}))
        row = dict(**ident,**aggregate(d,True))
        if meta['panel']=='main' and meta['subset']=='all':
            row['low'],row['high'] = paired_interval(d)
        marginals.append(row)
    for (bank,panel,rule),d in v.groupby(['bank','panel','rule']):
        key = dict(bank=bank,panel=panel,rule=rule)
        append(d,dict(**key,subset='all'))
        if panel=='main':
            for label,z in [('first',d[d['first']]),('later',d[~d['first']]),
                            ('start0',d[d.start==0]),*list(d.groupby('dataset'))]:
                append(z,dict(**key,subset=label))
    pd.DataFrame(counts).to_csv(E/'counts.csv',index=False,float_format='%.11g')
    pd.DataFrame(marginals).to_csv(E/'macro.csv',index=False,float_format='%.11g')
    # Sample-size diagnostic only. The heterogeneous development recordings do not
    # constitute a fresh, independent calibration or population certification.
    m = pd.DataFrame(counts).query("panel=='main' and bank=='current' and subset=='first'")
    m = m[['rule','windows','stop','joint_bad','yaw_bad']].copy()
    for field in ['joint_bad','yaw_bad']:
        m[field+'_iid_upper'] = beta.ppf(.95,m[field]+1,m.stop-m[field])
    m.to_csv(E/'first_iid_sensitivity.csv',index=False,float_format='%.11g')
    z = v.query("bank=='current' and panel=='main' and rule=='P99' and stop==1")
    z[['dataset','unit','start','first','at','peak','sd_deg','yaw_deg','yaw_rmse',
       'xy_m','xy_rmse','yaw_bad','yaw_other','joint_bad','joint_other','joint_rescue',
       'changed','net','ever_flip','net_hard','net_yaw','net_yaw_hard']].to_csv(
           E/'p99.csv',index=False,float_format='%.11g')
    v.query("bank=='current' and rule=='P99' and hard_loss==1")[
        ['panel','file','at','peak','sd_deg','yaw_deg','yaw_any','joint_bad','net_hard',
         'net_yaw_hard','net']].to_csv(E/'p99_losses.csv',index=False,float_format='%.11g')
    # Do not fill missing hindsight times with zero. A label needs two seconds
    # of data but its decision time (not its label time) is capped at 20 s.
    audit = v.query("bank=='current' and rule=='P99'").copy()
    audit['status'] = np.select([audit.stop.eq(0),audit.labeled.eq(0),audit.joint_bad.eq(1)],
                                ['no_cut','missing','bad'],default='good')
    timing = []
    for (panel,label),g in audit.groupby(['panel','status']):
        later = g.later_lead.notna()
        same = g.later_same.notna()
        timing.append(dict(panel=panel,status=label,n=len(g),complete=g.complete_ticks.eq(301).sum(),
                           ever_lead=g.first_lead.count(),ever_any=g.first_any.count(),
                           later_lead=later.sum(),later_same=same.sum(),later_any=g.later_any.count(),
                           later_lead_only=(later&~same).sum(),
                           median_delay=(g.later_lead-g['at']).dropna().median()))
    pd.DataFrame(timing).to_csv(E/'timing_oracle.csv',index=False,float_format='%.11g')
    print(m.to_string(index=False))


if __name__=='__main__':
    build()
