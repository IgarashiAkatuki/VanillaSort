"""Identify simultaneous waveform modes inside a unit from collision-subtracted voltage."""
import numpy as np
import spikeinterface as si
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from vanillasort.engine._legacy import vanillasort_pipeline as core

V = core.parallel.voltage


def _features(signal,t,ch):
    a=signal[t[:,None,None]+np.arange(-13,24)[None,:,None],ch[None,None,:]]
    a=a-a.mean(axis=1,keepdims=True)
    a=(a[:,:36:3]+a[:,1:37:3]+a[:,2:37:3])/3
    return a.reshape(len(t),-1)


def _assess(i,t,ch,y,white):
    model=GaussianMixture(n_components=2,n_init=2,random_state=17,reg_covar=.01).fit(y)
    prob=model.predict_proba(y)
    mask=prob[:,0]>.5
    if mask.sum()>len(t)*.5:mask=~mask
    if mask.sum()<max(45,len(t)*.08):return None
    mean=model.means_.ravel()
    var=model.covariances_.ravel()
    sep=float(abs(mean[1]-mean[0])/np.sqrt(np.mean(var)))
    err=float(np.minimum(prob[:,0],prob[:,1]).mean())
    bic=float((GaussianMixture(n_components=1,reg_covar=.01).fit(y).bic(y)-model.bic(y))/len(y))
    if sep<1.6 or bic<.035 or err>.16:return None
    folds=(t//30000)%2
    delta=[]
    templates=[]
    for sel in (mask,~mask):
        centers2=[]
        for fold in (0,1):
            ticks=t[sel&(folds==fold)]
            if len(ticks)<17:break
            ticks=ticks[np.linspace(0,len(ticks)-1,min(len(ticks),160),dtype=int)]
            waves=white[ticks[:,None,None]+np.arange(-18,29)[None,:,None],ch]
            centers2.append(np.median(waves,axis=0))
        if len(centers2)!=2:break
        templates.append(centers2)
    if len(templates)!=2:return None
    h1,h2=np.mean(templates,axis=1)
    shiftcos=max(V.cosine(h1[max(0,lag):min(47,47+lag)],h2[max(0,-lag):min(47,47-lag)]) for lag in (-3,-2,-1,0,1,2,3))
    # A scale change alone is compatible with a single unit.
    for f0 in (0,1):
        a,b=templates[0][f0],templates[1][f0]
        scale=np.sum(a*b)/max(np.sum(b*b),1e-8)
        delta.append(a-scale*b)
    diff_repeat=V.cosine(*delta)
    amp=float(min(np.linalg.norm(d) for d in delta))
    counts=np.histogram(t,bins=np.arange(0,len(white)+120000,120000))[0]
    child=np.histogram(t[mask],bins=np.arange(0,len(white)+120000,120000))[0]
    frac=mask.mean()
    if not np.any(counts>=10):return None
    coverage=float((np.minimum(child[ counts>=10]/np.maximum(counts[counts>=10],1),frac)/frac).mean())
    details=dict(index=i,separation=sep,bic=bic,error=err,cos=float(shiftcos),delta_repeat=float(diff_repeat),
                 contrast=amp,coverage=coverage,fraction=float(frac),count=int(mask.sum()))
    major,minor=t[~mask],t[mask]
    def pairs(lo,hi):
        return int((np.searchsorted(major,minor+hi+1)-np.searchsorted(major,minor+lo)
                    +np.searchsorted(major,minor-lo+1)-np.searchsorted(major,minor-hi)).sum())
    details["near"]=pairs(25,60)
    details["chance"]=pairs(110,410)*36/301
    return i,minor,details


def modes(residual,white,grid,base,*,search=False):
    trains,centers,channels,banks,rep=grid
    results=[]
    for i,train in enumerate(trains):
        t=train[(train>=24)&(train<len(white)-32)]
        if len(t)<125:continue
        h=np.median(banks[:,i],axis=0)
        used=np.argsort(-(h*h).sum(axis=0))[:min(12,h.shape[1])]
        ch=channels[i,used]
        x=_features(residual,t,ch)
        # Remove within-train motion over several seconds. Both children should
        # be present simultaneously when a flat cluster is actually a mixture.
        for g in np.unique(t//120000):
            ids=t//120000==g
            if ids.sum()>=12:x[ids]-=np.median(x[ids],axis=0)
        sub=x[np.linspace(0,len(x)-1,min(len(x),2000),dtype=int)]
        _,axes=np.linalg.eigh(sub.T@sub)
        f=np.ascontiguousarray(x@axes[:,-6:])
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            pre=KMeans(n_clusters=2,n_init=3,random_state=47).fit_predict(f)
        if np.unique(pre).size<2:continue
        direction=f[pre==1].mean(axis=0)-f[pre==0].mean(axis=0)
        direction/=max(np.linalg.norm(direction),1.e-6)
        directions=[(f@direction,"main")]
        if search:
            scales=np.maximum(f.std(axis=0),.1)
            balanced=f/(scales/np.median(scales))**.7
            g=KMeans(n_clusters=2,n_init=3,random_state=47).fit_predict(balanced)
            if np.unique(g).size==2:
                diff=balanced[g==1].mean(axis=0)-balanced[g==0].mean(axis=0)
                directions.append((balanced@diff/max(np.linalg.norm(diff),1.e-6),"balanced"))
            directions.extend((f[:,j],f"pc{j}") for j in (-1,-2,-3))
        previous=[]
        for values,source in directions:
            if any(abs(np.corrcoef(values,prior)[0,1])>.96 for prior in previous):continue
            previous.append(values)
            row=_assess(i,t,ch,values[:,None],white)
            if row:
                row[2]["direction"]=source
                results.append(row)
    return results


def apply_modes(base,offers,rule):
    thresholds={"strict":(3.0,.085,.89,.73,5.),"moderate":(2.6,.06,.94,.65,4.),
                "open":(2.25,.04,.96,.58,3.8),"validated":(2.6,.06,.94,.65,4.)}
    sep,bic,cos,repeat,contrast=thresholds[rule]
    trains={u:base.get_unit_spike_train(u) for u in base.unit_ids}
    numeric=np.issubdtype(base.unit_ids.dtype,np.integer)
    new=max(map(int,trains),default=-1)+1 if numeric else 1
    decisions=[]
    passing=[]
    for i,t,d in offers:
        ordinary=(d["separation"]>=sep and d["bic"]>=bic and d["cos"]<=cos and d["delta_repeat"]>=repeat and d["contrast"]>=contrast and d["coverage"]>=.60)
        if rule=="validated":
            if d["chance"]>=4 and d["near"]<.22*d["chance"]:continue
            similar=(d["separation"]>=3.1 and d["bic"]>=.10 and d["cos"]<.992 and d["delta_repeat"]>=.73 and d["contrast"]>=4.5 and d["coverage"]>=.76 and d["near"]>=max(4,.48*d["chance"]))
            ordinary |= similar
        if ordinary:
            # Prefer the original high-variance direction whenever it passed.
            priority=(d.get("direction","main")=="main",d["separation"]*d["delta_repeat"]*d["coverage"])
            passing.append((i,priority,t,d))
    selected={}
    for i,priority,t,d in passing:
        if i not in selected or priority>selected[i][0]:selected[i]=(priority,t,d)
    for i,(_,t,d) in sorted(selected.items()):
        uid=base.unit_ids[i]
        trains[uid]=np.setdiff1d(trains[uid],t,assume_unique=True)
        key=new if numeric else f"{uid}_split_{new}"
        while key in trains:
            new+=1
            key=new if numeric else f"{uid}_split_{new}"
        trains[key]=t
        new+=1
        decisions.append(d)
    if not decisions:return base,decisions
    result=si.NumpySorting.from_unit_dict(trains,base.sampling_frequency)
    indices=np.r_[np.arange(len(base.unit_ids)),[d["index"] for d in decisions]]
    for key in base.get_property_keys():
        result.set_property(key,base.get_property(key)[indices])
    for key in base.get_annotation_keys():
        result.annotate(**{key:base.get_annotation(key)})
    return result,decisions
