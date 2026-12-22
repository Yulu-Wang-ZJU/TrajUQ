import numpy as np
import pandas as pd


POOL_WEIGHTING = "equal_question_v1"


def question_weights(frame):
    """Give each original question unit mass within one pooled QA comparison."""
    counts = frame.groupby(["dataset", "question"], sort=False)["question"].transform("size")
    return 1.0 / counts.to_numpy(dtype=float)


def bootstrap(d):
    keys=d[['cluster_id','dataset']].drop_duplicates().sort_values('cluster_id').reset_index(drop=True)
    assert keys.cluster_id.is_unique
    lookup={s:i for i,s in enumerate(keys.cluster_id)}
    index=d.cluster_id.map(lookup).to_numpy(int)
    rng=np.random.default_rng(20260815)
    mult=np.zeros((2000,len(keys)),dtype=np.int16)
    for task,g in keys.groupby('dataset',sort=True):
        ids=g.index.to_numpy()
        for b in range(2000):
            mult[b,ids]=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))
    return index,mult

def summarize(values, weights, ix, mult, level=.95):
    a=np.bincount(ix,weights=np.asarray(values)*weights,minlength=mult.shape[1])
    b=np.bincount(ix,weights=weights,minlength=mult.shape[1])
    draws=(mult@a)/(mult@b)
    lo,hi=np.quantile(draws,[(1-level)/2,(1+level)/2])
    return dict(value=float(a.sum()/b.sum()),se=float(draws.std(ddof=1)),ci_low=float(lo),ci_high=float(hi))

def losses(d,q):
    r=d.C.to_numpy()/d.K.to_numpy()
    qc=np.clip(q,1e-12,1-1e-12)
    return dict(brier=q*q-2*q*r+r,nll=-r*np.log(qc)-(1-r)*np.log1p(-qc))

def auc(d, q, *, coverage=False):
    """C.2 trial-mass weighted AUROC over strata containing both outcomes."""
    total=mass=0.
    eligible = 0
    strata = d.groupby(['family','scale','dataset','prefix_name'],sort=True).indices
    for ids in strata.values():
        c=d.C.to_numpy()[ids]; n=d.K.to_numpy()[ids]; w=d.question_weight.to_numpy()[ids]
        order=np.argsort(q[ids],kind='mergesort'); z=q[ids][order]
        a=(w*c)[order]; b=(w*(n-c))[order]
        if a.sum()==0 or b.sum()==0: continue
        starts=np.r_[0,np.flatnonzero(np.diff(z)!=0)+1]
        aa=np.add.reduceat(a,starts); bb=np.add.reduceat(b,starts)
        value=np.sum(aa*(np.cumsum(bb)-.5*bb))/(a.sum()*b.sum())
        weight=np.sum(w*n); total+=value*weight; mass+=weight
        eligible += 1
    value = total / mass if mass else np.nan
    if coverage:
        return value, eligible, len(strata), mass / np.dot(d.question_weight, d.K)
    return value

def draws_stat(x, w, ix, mult):
    a=np.bincount(ix,weights=x*w,minlength=mult.shape[1])
    b=np.bincount(ix,weights=w,minlength=mult.shape[1])
    return a.sum()/b.sum(),(mult@a)/(mult@b)

def stat(point,draws,level=.95):
    l,h=np.quantile(draws,[(1-level)/2,(1+level)/2])
    return dict(value=float(point),se=float(np.std(draws,ddof=1)),ci_low=float(l),ci_high=float(h),level=level)

def auc_draws(d,q,ix,mult):
    """Count-weighted within-stratum AUROC, preserving tied score mass."""
    num=np.zeros(len(mult)); den=np.zeros(len(mult)); pn=pdn=0.
    c=d.C.to_numpy(); n=d.K.to_numpy(); w=d.question_weight.to_numpy()
    for ids in d.groupby(['family','scale','dataset','prefix_name'],sort=True).indices.values():
        order=ids[np.argsort(q[ids],kind='mergesort')]; score=q[order]
        starts=np.r_[0,np.flatnonzero(np.diff(score)!=0)+1]
        counts=np.vstack([np.ones(len(order)),mult[:,ix[order]]])
        aa=np.add.reduceat(counts*(w*c)[order],starts,axis=1)
        bb=np.add.reduceat(counts*(w*(n-c))[order],starts,axis=1)
        total_a=aa.sum(1); total_b=bb.sum(1); mass=total_a+total_b
        valid=(total_a>0)&(total_b>0)
        val=np.zeros(len(counts)); val[valid]=(aa[valid]*(np.cumsum(bb[valid],axis=1)-.5*bb[valid])).sum(1)/(total_a[valid]*total_b[valid])
        mass*=valid; pn+=val[0]*mass[0]; pdn+=mass[0];num+=val[1:]*mass[1:]; den+=mass[1:]
    assert np.all(den>0)
    return pn/pdn,num/den

def basic_scopes(d,models=False):
    yield 'Pooled',np.ones(len(d),bool)
    for t in sorted(d.dataset.unique()):yield t,d.dataset.eq(t).to_numpy()
    if models:
        for f,s in d[['family','scale']].drop_duplicates().itertuples(index=False,name=None):
            yield f+'/'+s,(d.family.eq(f)&d.scale.eq(s)).to_numpy()
