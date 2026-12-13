"""Use short-interval pairs as independent evidence for coexisting waveform populations."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from scipy.stats import binom
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from vanillasort.engine._legacy.fragment_pairs import refractory_window


def _short_pairs(t,lo,hi):
    a,b=np.searchsorted(t,t+lo),np.searchsorted(t,t+hi,side="right")
    i=np.repeat(np.arange(len(t)),b-a)
    if not len(i):return i,i
    j=np.concatenate([np.arange(l,r) for l,r in zip(a,b) if r>l])
    return i,j


def _cos(a,b):
    return (a*b).sum()/max(1e-8,np.linalg.norm(a)*np.linalg.norm(b))


def _pair_direction(pc,t,isolated,pairs):
    """Learn a waveform contrast from close pairs in the opposite time folds."""
    i,j=pairs
    folds=(t//30000)%2
    sigmas=np.maximum(pc[isolated].std(axis=0),.35)
    x=pc/sigmas
    axes=[]
    for fold in (0,1):
        used=(folds[i]==fold)&(folds[j]==fold)&(t[j]-t[i]>=49)
        if used.sum()<12:return None
        dx=x[j[used]]-x[i[used]]
        dx-=np.mean(dx,axis=0)
        # Clip the leverage of a single mistaken detection.
        norm=np.linalg.norm(dx,axis=1)
        dx*=np.minimum(1,np.quantile(norm,.85)/np.maximum(.05,norm))[:,None]
        _,basis=np.linalg.eigh(dx.T@dx)
        axes.append(basis[:,-1])
    agree=float(axes[0]@axes[1])
    if abs(agree)<.65:return None
    if agree<0:axes[1]=-axes[1]
    cross=np.empty(len(t))
    for fold in (0,1):
        held=folds==fold
        y=x@axes[1-fold]
        train=y[~held&isolated]
        cross[held]=(y[held]-np.median(train))/max(.1,1.4826*np.median(abs(train-np.median(train))))
    return cross


def _classify(direction,t,clean,waves,pairs,unit,source):
    # Estimate the decision boundary from isolated spikes. Short-ISI pairs
    # participate only in a subsequent test of the suggested partition.
    y=direction[:,None]
    ii=np.flatnonzero(clean)
    if len(ii)>2600:ii=ii[np.linspace(0,len(ii)-1,2600,dtype=int)]
    m=GaussianMixture(n_components=2,n_init=2,reg_covar=.03,random_state=49).fit(y[ii])
    p=m.predict_proba(y)
    label=p[:,0]>.5
    if label.sum()>len(t)*.5:label=~label
    frac=label.mean()
    if label.sum()<max(40,.065*len(t)):return None
    separation=float(np.abs(np.diff(m.means_.ravel()))[0]/max(.1,np.sqrt(np.mean(m.covariances_))))
    if separation<1.8:return None
    i,j=pairs
    forward=int((label[i]&~label[j]).sum());reverse=int((~label[i]&label[j]).sum())
    cross=forward+reverse
    epoch=t//120000
    counts=np.bincount(epoch);kids=np.bincount(epoch,weights=label,minlength=len(counts))
    rates=(kids+2*frac)/(counts+2)
    pair_chance=float(np.mean(2*rates[epoch[i]]*(1-rates[epoch[i]])))
    pval=float(binom.sf(cross-1,len(i),min(1,pair_chance)))
    if pval>.25:return None
    coverage=float(np.mean(np.minimum(kids[counts>=12]/counts[counts>=12],frac)/frac))
    # Compare independently averaged waveforms from alternating one-second blocks.
    # Scale and up to four samples of alignment cannot by themselves define a cell.
    folds=(t//30000)%2
    means=[]
    for keep in (label,~label):
        hh=[]
        for fold in (0,1):
            use=np.flatnonzero(keep&clean&(folds==fold))
            if len(use)<12:return None
            use=use[np.linspace(0,len(use)-1,min(len(use),220),dtype=int)]
            hh.append(np.median(waves[use],axis=0))
        means.append(hh)
    h1,h2=np.mean(means,axis=1)
    similarities=[]
    for lag in range(-4,5):
        a=h1[4:-4];b=h2[4+lag:len(h2)-4+lag]
        similarities.append(_cos(a,b))
    best=int(np.argmax(similarities)); lag=best-4
    diff=[]
    for child,parent in zip(*means):
        a=child[4:-4];b=parent[4+lag:len(parent)-4+lag]
        diff.append(a-b*((a*b).sum()/max(1e-8,(b*b).sum())))
    repeat=float(_cos(*diff))
    own_rep=min(float(_cos(*hh)) for hh in means)
    return dict(unit=unit,t=t[label],source=source,separation=separation,
                error=float(np.min(p,axis=1).mean()),coverage=coverage,fraction=float(frac),
                cos=float(max(similarities)),repeat=repeat,self_repeat=own_rep,
                contrast=float(min(np.linalg.norm(d) for d in diff)),pairs=len(i),
                forward=forward,reverse=reverse,null=pair_chance,p=pval)


def _offers(white,rec,window,unit_train,*,spatial=False):
    unit,train=unit_train
    t=train[(train>=24)&(train<len(white)-32)]
    if len(t)<150:return []
    pairs=_short_pairs(t,28,max(46,int(.9*window)))
    if len(pairs[0])<max(7,.006*len(t)):return []
    d=np.diff(t)
    isolated=(np.r_[400,d]>190)&(np.r_[d,400]>190)
    if isolated.sum()<85:return []
    ids=np.flatnonzero(isolated)
    ids=ids[np.linspace(0,len(ids)-1,min(250,len(ids)),dtype=int)]
    offsets=np.arange(-15,25)
    snippet=white[t[ids,None]+offsets]
    med=np.median(snippet,axis=0)
    power=(med*med).sum(axis=0)
    spread=np.percentile(snippet,82,axis=0)-np.percentile(snippet,18,axis=0)
    score=power+.18*np.maximum(0,(spread*spread).sum(axis=0)-130)
    ch=np.argsort(-score)[:min(18,white.shape[1])]
    waves=np.ascontiguousarray(white[t[:,None,None]+offsets[None,:,None],ch],np.float32)
    waves-=.5*(waves[:,:3].mean(axis=1,keepdims=True)+waves[:,-3:].mean(axis=1,keepdims=True))
    # Waveform, amplitude and spatial footprint all enter the same representation.
    x=waves[:,2:38].reshape(len(t),12,3,len(ch)).mean(axis=2).reshape(len(t),-1)
    epochs=t//120000
    for k in np.unique(epochs):
        mask=epochs==k
        x[mask]-=np.median(x[mask],axis=0)
    sub=x[isolated]
    if len(sub)>2600:sub=sub[np.linspace(0,len(sub)-1,2600,dtype=int)]
    val,axes=np.linalg.eigh(sub.T@sub)
    components=10
    pc=x@axes[:,-components:]
    scales=np.maximum(np.sqrt(np.maximum(val[-components:],0)/len(sub)),.25)
    pc=pc/(scales/np.median(scales))**.45
    pair_axis=_pair_direction(pc,t,isolated,pairs)
    pc=pc[:,-6:]
    fit=pc[isolated]
    if len(fit)>2700:fit=fit[np.linspace(0,len(fit)-1,2700,dtype=int)]
    group=KMeans(n_clusters=2,n_init=3,random_state=41).fit_predict(fit)
    if np.unique(group).size<2:return []
    contrast=fit[group==1].mean(axis=0)-fit[group==0].mean(axis=0)
    within=fit.copy()
    for n in (0,1):within[group==n]-=fit[group==n].mean(axis=0)
    cov=within.T@within/len(fit)
    regularized=cov+np.eye(len(contrast))*.20*np.trace(cov)/len(contrast)
    axis=np.linalg.solve(regularized,contrast)
    tests=[(pc@(axis/max(1e-8,np.linalg.norm(axis))),"discriminant"),
           (pc@(contrast/max(1e-8,np.linalg.norm(contrast))),"centers"),(pc[:,-1],"pc1"),(pc[:,-2],"pc2")]
    if pair_axis is not None:tests.append((pair_axis,"crossfit_pairs"))
    if spatial:
        from vanillasort.engine._legacy.spatial_modes import directions
        tests.extend(directions(waves,t,isolated,pairs))
    output=[];seen=[]
    for raw,source in tests:
        if any(abs(_cos(raw,v))>.96 for v in seen):continue
        seen.append(raw)
        offer=_classify(raw,t,isolated,waves,pairs,unit,source)
        if offer is not None:output.append(offer)
    return output


def find(signal,recording,sorting,workers=4,*,spatial=False):
    trains=[sorting.get_unit_spike_train(i) for i in sorting.unit_ids]
    window=refractory_window(trains)
    with threadpool_limits(1),ThreadPoolExecutor(workers) as pool:
        groups=list(pool.map(partial(_offers,signal,recording,window,spatial=spatial),enumerate(trains)))
    return [d for group in groups for d in group],window


def apply(sorting,offers,mode):
    import spikeinterface as si
    params={"strict":(.0003,2.50,.66,.67,.67),"balanced":(.003,2.17,.54,.60,.60),
            "open":(.015,1.90,.43,.52,.52)}
    p,sep,rep,cov,stable=params[mode]
    good={}
    for d in offers:
        if not (d["p"]<=p and d["separation"]>=sep and d["repeat"]>=rep and d["coverage"]>=cov
                 and d["self_repeat"]>=stable and d["contrast"]>=3.3 and min(d["forward"],d["reverse"])>=2):continue
        advantage=(d["forward"]+d["reverse"])/d["pairs"]-d["null"]
        quality=advantage+.20*d["repeat"]+.05*min(d["separation"],5)
        if d["unit"] not in good or quality>good[d["unit"]][0]:good[d["unit"]]=(quality,d)
    if not good:return sorting,[]
    trains={u:sorting.get_unit_spike_train(u) for u in sorting.unit_ids}
    integer=np.issubdtype(sorting.unit_ids.dtype,np.integer)
    next_id=max(map(int,trains))+1 if integer else 0
    meta=list(range(len(trains)));decisions=[]
    for k,(_,d) in sorted(good.items()):
        uid=sorting.unit_ids[k];child=d["t"]
        key=next_id if integer else f"{uid}_verified_{next_id}"
        while key in trains:
            next_id+=1;key=next_id if integer else f"{uid}_verified_{next_id}"
        trains[uid]=np.setdiff1d(trains[uid],child,assume_unique=True)
        trains[key]=child;next_id+=1;meta.append(k)
        decisions.append({key:v for key,v in d.items() if key!="t"})
    result=si.NumpySorting.from_unit_dict(trains,sorting.get_sampling_frequency())
    for name in sorting.get_property_keys():
        result.set_property(name,sorting.get_property(name)[meta])
    for name in sorting.get_annotation_keys():
        result.annotate(**{name:sorting.get_annotation(name)})
    return result,decisions
