"""Screen terminal fragments using normalized local templates and a cross-refractory test."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from numba import njit
from scipy.stats import poisson
from scipy.spatial.distance import cdist
from vanillasort.engine._legacy import fragment_link as link


@njit(cache=True,nogil=True)
def _ccg(a,b,lag,radius):
    hist=np.zeros(2*radius+1,np.int32)
    k=0
    for x in a:
        while k<len(b) and b[k]-lag<x-radius:
            k+=1
        j=k
        while j<len(b) and b[j]-lag<=x+radius:
            hist[b[j]-lag-x+radius]+=1
            j+=1
    return hist


def refractory_window(trains):
    """Estimate the end of the population refractory trough in sample units."""
    profiles=[]
    counts=np.array([len(t) for t in trains])
    for t in trains:
        if len(t)<max(100,np.median(counts)*.50):
            continue
        h=_ccg(t,t,0,360)[361:]
        # Consecutive 0.2 ms bins, positive lags only; no self-pair at zero.
        n=h.reshape(-1,6).sum(axis=1)
        if n[32:57].sum()<12:continue
        profiles.append(n/max(.25,n[32:57].mean()))
    if len(profiles)<6:
        return 54
    profiles=np.asarray(profiles)
    early=profiles[:,3:9].mean(axis=1)
    selected=profiles[early<=np.quantile(early,.68)]
    profile=selected.mean(axis=0)
    profile=np.convolve(profile,[.25,.5,.25],mode="same")
    for k in range(6,25):
        if np.min(profile[k:k+2])>=.54:return (k+1)*6
    return 150


def describe(white,rec,sorting,workers=4):
    loc=rec.get_channel_locations(); dist=cdist(loc,loc);np.fill_diagonal(dist,np.inf)
    pitch=float(np.median(dist.min(axis=1)))
    trains=[sorting.get_unit_spike_train(i) for i in sorting.unit_ids]
    refractory=refractory_window(trains)
    with ThreadPoolExecutor(workers) as pool:
        pr=list(pool.map(partial(link.unit_profile,white,coords=loc,noise=True),trains))
    from vanillasort.engine._legacy.voltage_post import V
    group=V.spatial_groups(rec)
    edges=[]
    for i,a in enumerate(pr):
        if a is None:continue
        for j in range(i):
            b=pr[j]
            if b is None or group[a["main"]]!=group[b["main"]]:continue
            if min(a["count"],b["count"])<28:continue
            distance=np.linalg.norm(a["loc"]-b["loc"])
            if distance>max(65,3*pitch):continue
            ch=np.argsort(-(a["energy"]/max(1e-8,a["energy"].max())+b["energy"]/max(1e-8,b["energy"].max())))[:18]
            cos,lag=link._similar(a["h"],b["h"],ch,range(-10,11))
            if cos<.60:continue
            ratio=min(a["norm"],b["norm"])/max(a["norm"],b["norm"],1e-8)
            rel=np.sqrt(a["reliability"]*b["reliability"])
            normalized=cos/max(.32,rel)
            common=[(k,k) for k in a["epochs"].keys() & b["epochs"].keys()]
            if not common:
                common=sorted(((r,s) for r in a["epochs"] for s in b["epochs"]),key=lambda x:abs(x[0]-x[1]))[:4]
            common=sorted(common)
            if len(common)>9:
                common=[common[k] for k in np.linspace(0,len(common)-1,9,dtype=int)]
            local=[]
            for r,s in common:
                ca=link._similar(a["epochs"][r],b["epochs"][s],ch,range(lag-2,lag+3))[0]
                local.append(ca/np.sqrt(a["quality"][r]*b["quality"][s]))
            local=float(np.median(local)) if local else normalized
            h=_ccg(trains[i],trains[j],lag,360)
            d=np.abs(np.arange(-360,361))
            annulus=h[(d>28)&(d<=70)].sum()
            flank=h[(d>100)&(d<=340)].sum()*42/240
            a_hist,b_hist=a["hist"],b["hist"]
            chance=2*42*(a_hist@b_hist)/link.BIN
            expected=.65*flank+.35*chance
            overlap=float(np.minimum(a_hist/a["count"],b_hist/b["count"]).sum())
            near=h[(d>8)&(d<=65)].sum()
            zero=h[d<=8].sum()/min(a["count"],b["count"])
            vn=max(0.,-np.corrcoef(a_hist,b_hist)[0,1]) if min(a_hist.std(),b_hist.std())>0 else 0.
            low,high=24,max(40,int(.87*refractory))
            nn=int(h[(d>low)&(d<=high)].sum())
            ee=.75*h[(d>175)&(d<=350)].sum()*(high-low)/175+.25*2*(high-low)*(a_hist@b_hist)/link.BIN
            edges.append(dict(i=i,j=j,lag=lag,cos=float(cos),local=local,norm=float(normalized),
                              ratio=float(ratio),dist=float(distance),rel=float(rel),overlap=overlap,
                              exp=float(expected),n=int(annulus),p=float(poisson.cdf(annulus,expected)),
                              near=int(near),zero=float(zero),anticorr=float(vn),refractory=refractory,
                              adaptive_n=nn,adaptive_exp=float(ee),count_ratio=min(a["count"],b["count"])/max(a["count"],b["count"])))
    return edges


def permitted(d,mode):
    # Compare neighboring trains outside the detector's tightest duplicate veto.
    # Strong anti-correlated activity permits a larger spatial shape change over time.
    same=d["norm"]>=.91 and d["local"]>=.86 and d["cos"]>=.72 and d["ratio"]>=.41
    adjacent=d["anticorr"]>=.46 and d["overlap"]<.60 and d["norm"]>=.83 and d["local"]>=.80 and d["ratio"]>=.42
    trough=d["exp"]>=3.0 and d["n"]<=.36*d["exp"] and d["p"]<.065
    quiet=d["overlap"]<=.32 and d["n"]<=1 and d["near"]<=max(1,.48*d["exp"])
    if mode=="strict":
        return (same or adjacent) and trough and d["zero"]<.09
    if mode=="temporal":
        return (same and trough or adjacent and (trough or quiet)) and d["zero"]<.12
    if mode.startswith("adaptive"):
        n,e=d["adaptive_n"],d["adaptive_exp"]
        strict=mode=="adaptive_strict"
        nearly=(d["cos"]>=(.961 if strict else .944) and d["norm"]>=.963 and d["ratio"]>=.77
                and d["dist"]<=12 and d["count_ratio"]<=.56)
        plausible=(d["cos"]>=.82 and d["norm"]>=.90 and d["local"]>=.84 and d["ratio"]>=.63)
        lean=n<=max(1,(.47 if strict else .62)*e)
        unlikely=e>=3.0 and poisson.cdf(n,e)<(.035 if strict else .095)
        return d["zero"]<.11 and ((nearly and lean) or (plausible and unlikely and n<.50*e))
    return (same or adjacent) and (trough or quiet) and d["zero"]<.14


def join(base,edges,mode,length):
    import spikeinterface as si
    trains={k:base.get_unit_spike_train(uid) for k,uid in enumerate(base.unit_ids)}
    taken=set();decisions=[]
    for d in sorted((d for d in edges if permitted(d,mode)),
                    key=lambda d:-(.5*d["norm"]+.5*d["local"]+.2*d["anticorr"]-.08*d["p"])):
        i,j,lag=d["i"],d["j"],d["lag"]
        if i in taken or j in taken:continue
        if len(trains[i])<len(trains[j]):
            i,j,lag=j,i,-lag
        moved=trains[j]-lag
        moved=moved[(moved>=0)&(moved<length)]
        t=trains[i]
        where=np.searchsorted(t,moved)
        dist=np.minimum(abs(t[np.minimum(len(t)-1,where)]-moved),abs(t[np.maximum(0,where-1)]-moved))
        trains[i]=np.sort(np.r_[t,moved[dist>12]])
        del trains[j]
        taken.update((i,j));decisions.append([i,j,lag])
    if not decisions:return base,decisions
    keys=np.array(list(trains),int)
    result=si.NumpySorting.from_unit_dict({base.unit_ids[k]:t for k,t in trains.items()},base.sampling_frequency)
    base.select_units(base.unit_ids[keys]).copy_metadata(result)
    return result,decisions
