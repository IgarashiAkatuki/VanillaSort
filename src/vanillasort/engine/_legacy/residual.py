"""Learn candidate neurons in the residual voltage and confirm them on other time blocks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine._legacy.multiview import nearest

V=core.parallel.voltage
FS=30000
K=12


def residual_voltage(white,rec,base,folder):
    with ThreadPoolExecutor(4) as pool:
        grid=core.parallel._voltage_grid(white,rec,base,pool,4)
    dest=Path(folder)/"residual.npy"
    V.catalog(white,rec,base,model=grid,residual_path=dest,only_subtract=True)
    residual=np.load(dest,mmap_mode="r") if dest.exists() else white
    _,_,channels,bank,_=grid
    h=np.zeros((len(channels),V.WIDTH,white.shape[1]),np.float32)
    for i,c in enumerate(channels):h[i][:,c]=np.median(bank[:,i],axis=0)
    return residual,h


def find_sites(signal,nbr):
    times=[[] for _ in nbr]
    for start in range(0,len(signal),FS):
        lo=max(0,start-28)
        hi=min(len(signal),start+FS+28)
        x=np.asarray(signal[lo:hi])
        hp=uniform_filter1d(x,21,axis=0)-uniform_filter1d(x,5,axis=0)
        group=0.55*hp+0.15*(hp[:,nbr[:,1]]+hp[:,nbr[:,2]]+hp[:,nbr[:,3]])
        z=np.maximum(hp/np.maximum(V.mad(hp[::11]),0.05),group/np.maximum(V.mad(group[::11]),0.05))
        keep=(z>=3.65)&(z==maximum_filter1d(z,size=11,axis=0))
        for n in range(1,4): keep &= z>=z[:,nbr[:,n]]
        t,c=np.nonzero(keep)
        t=t+lo
        inside=(t>=max(45,start))&(t<min(start+FS,len(signal)-55))
        for ch in np.unique(c[inside]):
            times[ch].append(t[inside&(c==ch)])
    return [np.concatenate(row) if row else np.empty(0,np.int64) for row in times]


def clusters(signal,sites,nbr,main):
    channels=nbr[main,:min(K,signal.shape[1])]
    ticks=np.unique(np.concatenate([sites[i] for i in channels[:4]]))
    if len(ticks)<100:return []
    if len(ticks)>3200:ticks=ticks[np.linspace(0,len(ticks)-1,3200,dtype=int)]
    off=np.arange(-10,18,3)
    waves=signal[ticks[:,None,None]+off[None,:,None],channels[None,None,:8]]
    x=waves.reshape(len(ticks),-1)
    x=x-x.mean(axis=0)
    _,axes=np.linalg.eigh(x.T@x)
    f=np.ascontiguousarray(x@axes[:,-8:],np.float32)
    k=min(8,max(2,len(f)//90))
    labels=MiniBatchKMeans(n_clusters=k,batch_size=384,n_init=3,random_state=27).fit_predict(f)
    return [(ticks[labels==j],channels,"peaks") for j in range(k) if (labels==j).sum()>=54]


def proposals(signal,rec,base,donors,known):
    coords=rec.get_channel_locations()
    groups=V.spatial_groups(rec)
    dist=cdist(coords,coords)
    dist[groups[:,None]!=groups[None,:]]=np.inf
    width=min(K,min((groups==g).sum() for g in np.unique(groups)))
    nbr=np.argsort(dist,axis=1,kind="stable")[:,:width]
    sites=find_sites(signal,nbr)
    raw=[]
    for c in range(len(nbr)): raw.extend(clusters(signal,sites,nbr,c))
    trains=[base.get_unit_spike_train(u) for u in base.unit_ids]
    for donor in donors:
        for uid in donor.unit_ids:
            t=donor.get_unit_spike_train(uid)
            t=t[(t>44)&(t<len(signal)-54)]
            if len(t)<58:continue
            frac=np.array([(abs(nearest(t,s))<=12).mean() for s in trains])
            best=int(np.argmax(frac)) if len(frac) else None
            if best is not None and frac[best]>0.85:continue
            sample=t[np.linspace(0,len(t)-1,min(85,len(t)),dtype=int)]
            coarse=np.median(signal[sample[:,None]+np.arange(-10,15)[None,:]],axis=0)
            c=np.sum(coarse**2,axis=0).argmax()
            raw.append((t,nbr[c],"donor"))
            if best is not None and frac[best]>0.24:
                extra=t[abs(nearest(t,trains[best]))>15]
                if len(extra)>=54:raw.append((extra,nbr[c],"unmatched"))
    candidates=[]
    known_norm=np.linalg.norm(known.reshape(len(known),-1),axis=1) if len(known) else []
    for times,ch,source in raw:
        halves=[]
        for fold in (0,1):
            t=times[(times//FS)%2==fold]
            if len(t)<23:break
            t=t[np.linspace(0,len(t)-1,min(len(t),180),dtype=int)]
            h,_=V.local_template(signal,t,ch)
            halves.append(h)
        if len(halves)!=2: continue
        h=(halves[0]+halves[1])*0.5
        repeat=V.cosine(*halves)
        norm=float(np.linalg.norm(h))
        if repeat<0.73 or norm<3.8:continue
        strongest=np.argsort(-np.sum(h*h,axis=0))
        if np.linalg.norm(h[:,strongest[1]])<0.20*np.linalg.norm(h[:,strongest[0]]):continue
        full=np.zeros((V.WIDTH,len(nbr)),np.float32)
        full[:,ch]=h/norm
        sim=0.
        if len(known):
            for lag in (-6,-3,0,3,6):
                a=full[max(0,lag):min(V.WIDTH,V.WIDTH+lag)]
                b=known[:,max(0,-lag):min(V.WIDTH,V.WIDTH-lag)]
                sim=max(sim,float(np.max(np.einsum("ntc,tc->n",b,a)/np.maximum(known_norm,1.e-6))))
        if sim>0.95:continue
        candidates.append(dict(ch=ch,halves=halves,full=full,repeat=repeat,norm=norm,known_cos=sim,
                               main=int(ch[strongest[0]]),source=source,seeds=times))
    accepted=[]
    for q in sorted(candidates,key=lambda x:-x["repeat"]*min(x["norm"],20)**0.4):
        # Collapse redundant seeds before the continuous scan.
        duplicate=False
        for r in accepted:
            if dist[q["main"],r["main"]]>4*max(10,dist[q["main"],nbr[q["main"],1]]):continue
            a,b=q["full"],r["full"]
            if max(float((a[max(0,d):min(V.WIDTH,V.WIDTH+d)]*b[max(0,-d):min(V.WIDTH,V.WIDTH-d)]).sum()) for d in (-4,-2,0,2,4))>0.91:
                duplicate=True
                break
        if not duplicate:accepted.append(q)
    return accepted


def scan(signal,rows,workers=3):
    if not rows:return []
    ch=np.array([r["ch"] for r in rows])
    banks=np.array([np.array([r["halves"][1-f] for r in rows]) for f in (0,1)])
    def block(start):
        lo,hi=max(0,start-64),min(len(signal),start+FS+64)
        h=banks[(start//FS)%2]
        score=V.projected_scores(np.asarray(signal[lo:hi]),h,ch)
        scale=np.maximum(0.01,V.mad(score[::11]))
        z=score/scale
        out=[]
        for i in range(len(rows)):
            ts=find_peaks(z[:,i],height=3.9,distance=14)[0]
            ns=find_peaks(-z[:,i],height=3.9,distance=14)[0]
            def interior(t):return t[(t+lo>=max(36,start))&(t+lo<min(start+FS,len(signal)-36))]
            ts,ns=interior(ts),interior(ns)
            out.append((ts+lo,z[ts,i],-z[ns,i]))
        return out
    with ThreadPoolExecutor(workers) as pool: blocks=list(pool.map(block,range(0,len(signal),FS)))
    return [tuple(np.concatenate(x) for x in zip(*[b[i] for b in blocks])) for i in range(len(rows))]


def catalog(white,recording,base,donors,folder):
    residual,known=residual_voltage(white,recording,base,folder)
    try:
        rows=proposals(residual,recording,base,donors,known)
        trains=[base.get_unit_spike_train(u) for u in base.unit_ids]
        result=[]
        for offset in range(0,len(rows),48):
            chunk=rows[offset:offset+48]
            for idx,(q,(t,z,neg)) in enumerate(zip(chunk,scan(residual,chunk))):
                for floor in (4.25,4.75,5.25,5.75,6.25):
                    ticks=t[z>=floor]
                    if len(ticks)<38:continue
                    decoy=(1+np.sum(neg>=floor))/len(ticks)
                    if decoy>0.25:continue
                    count=len(ticks)
                    isi=np.sum(np.diff(ticks)<30)/max(1,count*count*30/len(residual))
                    time_support=(abs(nearest(ticks,q["seeds"]))<=12).mean()
                    if time_support<0.07:continue
                    maxlock=max(((abs(nearest(ticks,r))<=18).mean() for r in trains),default=0.)
                    if maxlock>0.42:continue
                    shift=int(np.clip(np.argmin(q["full"][:,q["main"]])-V.LEFT+2,-7,7))
                    data={k:q[k] for k in ("repeat","norm","known_cos","main","source")}
                    result.append((ticks+shift,{**data,"candidate":offset+idx,
                           "floor":floor,"decoy":float(decoy),"count":count,"isi":float(isi),"support":float(time_support),"lock":float(maxlock)}))
        return result,len(rows)
    finally:
        if residual is not white:residual._mmap.close()


def add_units(base, catalog, rule):
    import spikeinterface as si
    rules={"strict":(.06,.18,.83,.62,.18),"moderate":(.12,.25,.78,.85,.12),"open":(.21,.32,.75,1.10,.09)}
    neg,lock,rep,isi,support=rules[rule]
    offers=[]
    for t,d in catalog:
        if d["decoy"]>neg or d["lock"]>lock or d["repeat"]<rep or d["isi"]>isi or d["support"]<support:continue
        weight=d["repeat"]*np.sqrt(len(t))*max(.2,1-2*d["decoy"])*(1-.5*d["lock"])
        offers.append((weight,t,d))
    accepted=[]
    info=[]
    for _,t,d in sorted(offers,key=lambda x:-x[0]):
        if any((abs(nearest(t,s))<=10).sum()>0.34*min(len(t),len(s)) for s in accepted):continue
        accepted.append(t)
        info.append(d)
    trains={u:base.get_unit_spike_train(u) for u in base.unit_ids}
    new_id=max(map(int,trains),default=-1)+1
    for i,t in enumerate(accepted):trains[new_id+i]=t
    return si.NumpySorting.from_unit_dict(trains,base.sampling_frequency),info
