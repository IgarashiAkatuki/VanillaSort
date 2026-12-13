"""Reconcile repeated VanillaSort predictions by their spike times, without reference labels."""
import numpy as np
import spikeinterface as si
from spikeinterface.comparison.comparisontools import make_match_count_matrix


def nearest(t, known):
    if not len(known):
        return np.full(len(t), 1<<30, dtype=np.int64)
    i=np.searchsorted(known,t).clip(0,len(known)-1)
    left=known[np.maximum(0,i-1)]-t
    right=known[i]-t
    return np.where(abs(left)<=abs(right),left,right)


def distinct(t, radius=24):
    if not len(t): return t
    t=np.unique(t)
    # Keep one representative for each refractory interval.
    accepted=[t[0]]
    for x in t[1:]:
        if x-accepted[-1]>radius: accepted.append(x)
    return np.asarray(accepted,dtype=np.int64)


def association(first, second):
    hits=make_match_count_matrix(first,second,12).to_numpy()
    a=first.count_num_spikes_per_unit(outputs="array")
    b=second.count_num_spikes_per_unit(outputs="array")
    return hits, 2*hits/np.maximum(1,a[:,None]+b)


def lag(t, ref):
    d=nearest(t,ref)
    d=d[abs(d)<=12]
    return int(np.rint(np.median(d))) if len(d) else 0


def ensemble(primary, a, b, mode="split"):
    """Protect the primary trains and reconcile units supported by both other fits."""
    if not min(len(s.unit_ids) for s in (primary,a,b)):
        return primary,dict(added=0,new_units=0,transferred=0)
    trains=lambda s:[s.get_unit_spike_train(x) for x in s.unit_ids]
    base,at,bt=map(trains,(primary,a,b))
    ab, similarity=association(a,b)
    _,ap=association(a,primary)
    _,bp=association(b,primary)
    best_b=similarity.argmax(axis=1)
    best_a=similarity.argmax(axis=0)
    matched=[]
    owner={}
    for i,j in enumerate(best_b):
        if best_a[j]!=i or similarity[i,j]<0.46 or ab[i,j]<32: continue
        x,y=at[i],bt[j]
        shift=lag(y,x)
        delta=nearest(x,y+shift)
        k=abs(delta)<=10
        t=distinct(x[k]+np.rint(0.5*delta[k]).astype(int))
        if len(t)<32: continue
        p,q=ap[i].argmax(),bp[j].argmax()
        strength=min(ap[i,p],bp[j,q])
        target=None
        if p==q and strength>=0.43 and ap[:,p].argmax()==i and bp[:,p].argmax()==j:
            target=int(p)
            owner[target]=(i,j)
        matched.append((i,j,t,target))
    out=[t.copy() for t in base]
    novel=[]
    adds=transfers=0
    for i,j,t,target in matched:
        if target is not None:
            t=t+lag(t,base[target])
            extra=t[abs(nearest(t,base[target]))>24]
            out[target]=np.sort(np.r_[out[target],extra])
            adds+=len(extra)
            continue
        if mode=="support": continue
        p,q=ap[i].argmax(),bp[j].argmax()
        overlap=max(ap[i,p],bp[j,q])
        if similarity[i,j]<0.54 or similarity[i,j]<overlap+0.12: continue
        fragment=p==q and int(p) in owner and overlap<0.58
        if overlap>=0.39 and not (mode=="split" and fragment): continue
        # A partial copy of an existing unit is poor evidence of a separate neuron.
        frac=[(abs(nearest(t,s))<=12).mean() for s in base]
        dominant=int(np.argmax(frac))
        if frac[dominant]>0.48:
            if not (mode=="split" and fragment and p==dominant): continue
            t=t+lag(t,base[dominant])
            mask=abs(nearest(out[dominant],t))<=10
            if mask.sum()>0.42*len(out[dominant]): continue
            transfers+=int(mask.sum())
            out[dominant]=out[dominant][~mask]
        if any((abs(nearest(t,s))<=12).mean()>0.35 for s in novel): continue
        novel.append(t)
    # Primary IDs are retained, new IDs follow in a separate numeric range.
    names=list(primary.unit_ids)
    next_id=max(map(int,names),default=-1)+1
    units=dict(zip(names,out))
    units.update({next_id+k:t for k,t in enumerate(novel)})
    sorting=si.NumpySorting.from_unit_dict(units,primary.sampling_frequency)
    return sorting,dict(added=adds,new_units=len(novel),new_unit_spikes=sum(map(len,novel)),transferred=transfers)
