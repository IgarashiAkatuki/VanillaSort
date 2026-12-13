"""Find overlapping units whose normalized multichannel footprints differ."""
import numpy as np
from sklearn.cluster import KMeans


def directions(waves,t,isolated,pairs):
    if len(pairs[0])<15:return []
    ii=np.flatnonzero(isolated)
    sample=ii[np.linspace(0,len(ii)-1,min(len(ii),330),dtype=int)]
    template=np.median(waves[sample],axis=0)
    # Resolve which channels carry a spike independently of its overall gain.
    # Time basis vectors come from the recording's own multichannel waveform.
    temporal,_,_=np.linalg.svd(template,full_matrices=False)
    basis=temporal[:,:3].T
    proj=np.einsum("nwk,hw->nkh",waves,basis,optimize=True)
    expected=template.T@basis.T
    norm=max(1e-5,float((expected*expected).sum()))
    gain=(proj*expected).sum(axis=(1,2))/norm
    sensitivity=(expected*expected).sum(axis=1)
    profile=proj-gain[:,None,None]*expected
    profile/=np.clip(gain,.60,1.52)[:,None,None]**.45
    profile*=np.clip(sensitivity/max(1e-6,sensitivity.max()),.08,1.)[None,:,None]**.16
    feature=profile.reshape(len(t),-1)
    for k in np.unique(t//120000):
        mask=t//120000==k
        feature[mask]-=np.median(feature[mask],axis=0)
    sample=ii[np.linspace(0,len(ii)-1,min(len(ii),2700),dtype=int)]
    sig,axes=np.linalg.eigh(feature[sample].T@feature[sample])
    comp=feature@axes[:,-9:]
    variances=np.maximum(np.sqrt(np.maximum(0,sig[-9:])/len(sample)),.25)
    comp/=variances**.48
    obs=comp[sample]
    assigned=KMeans(n_clusters=2,n_init=4,random_state=37).fit_predict(obs)
    if len(np.unique(assigned))<2:return []
    diff=obs[assigned==1].mean(axis=0)-obs[assigned==0].mean(axis=0)
    resid=obs.copy()
    for j in (0,1):resid[assigned==j]-=obs[assigned==j].mean(axis=0)
    cov=resid.T@resid/len(obs)
    a=np.linalg.solve(cov+.16*np.eye(len(diff))*np.trace(cov)/len(diff),diff)
    results=[(comp@(a/max(1e-8,np.linalg.norm(a))),"footprint"),(comp[:,-1],"footprint_pc")]
    from vanillasort.engine._legacy.refractory_split import _pair_direction
    cp=_pair_direction(comp,t,isolated,pairs)
    if cp is not None:results.append((cp,"footprint_pairs"))
    # Search for a symmetric bimodal projection amongst the dominant modes.
    # The contrast is fit on isolated spikes only. Refractory pairs are reserved
    # for the downstream acceptance test.
    z=np.clip(comp/np.maximum(comp[sample].std(axis=0),.35),-4.,4.)
    train=z[sample]-np.mean(z[sample],axis=0)
    true_cov=train.T@train/len(train)
    val,vec=np.linalg.eigh(true_cov)
    whitening=(vec/np.sqrt(np.maximum(val,.15)))@vec.T
    train=train@whitening
    length=np.linalg.norm(train,axis=1)
    train*=np.minimum(1.,np.quantile(length,.96)/np.maximum(.05,length))[:,None]
    rng=np.random.default_rng(59)
    mat=np.column_stack((np.eye(train.shape[1]),rng.normal(size=(train.shape[1],15))))
    mat/=np.linalg.norm(mat,axis=0)
    for _ in range(22):
        y=train@mat
        grad=(train.T@(y**3))/len(train)
        grad-=mat*(grad*mat).sum(axis=0)
        mat-=.15*grad
        mat/=np.maximum(1e-8,np.linalg.norm(mat,axis=0))
    y=train@mat
    kurt=np.mean(y**4,axis=0)/np.maximum(np.mean(y*y,axis=0)**2,.01)
    kept=[]
    for j in np.argsort(kurt):
        if any(abs(q@mat[:,j])>.76 for q in kept):continue
        kept.append(mat[:,j])
        results.append((z@(whitening@mat[:,j]),"footprint_bimodal"))
        if len(kept)==2:break
    return results
