"""Screen final events with two calibrated waveform scores and a per-unit change limit."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

# Exclude stable waveform geometry (peak position, polarity and spatial spread).
# The model sees fit evidence and spike timing, without channel, unit or recording IDs.
COMMON = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,18,19,20,21,22,23,24,25,26,27,28]


def predictors(data,novel):
    features=data["nx" if novel else "x"][:,COMMON]
    if novel:
        features=np.column_stack((features,data["raw"][:,:3]))
    return np.ascontiguousarray(features,np.float32)


def probabilities(data,models):
    from scipy.special import expit
    with threadpool_limits(1):
        result=[]
        for novel,model in zip((False,True),models):
            x=predictors(data,novel)
            if not len(x):
                result.append(np.empty(0,np.float32))
            elif model is not None:
                result.append(model.predict_proba(x)[:,1])
            else:
                # The fixed-rule control uses conditional amplitude, shape and z.
                a,z,s=data["nx" if novel else "x"][:,:3].T
                result.append(expit(2.6*(a-.6)+2.2*(s-.6)+.28*(z-(6.8 if novel else 4.))))
        return result


def apply(sorting,data,prob,policy):
    import spikeinterface as si
    from vanillasort.engine._legacy.voltage_post import core
    old_threshold,new_threshold,trim_cap,add_cap=policy[:4]
    adaptive=len(policy)>4
    existing,extra=prob
    v=sorting.to_spike_vector()
    if len(v)!=len(existing) or len(extra)!=len(data["t"]):
        raise ValueError("Observations must belong to this exact sorting.")
    if not len(v):
        return sorting,dict(removed=0,added=0)
    ticks,units=v["sample_index"],v["unit_index"]
    t,u=data["t"],data["u"]
    trains={};added=removed=0
    for k,uid in enumerate(sorting.unit_ids):
        ix=np.flatnonzero(units==k)
        offered=np.flatnonzero(u==k)
        threshold_old,threshold_new=old_threshold,new_threshold
        if adaptive and len(ix):
            # Estimate an F1 operating point for this train. A refractory-gated
            # catalog contains only a subset of missed events, especially for
            # weak templates. Give low-amplitude trains more unobserved mass.
            pooled=np.sort(np.r_[existing[ix],extra[offered]])[::-1]
            expected=pooled.sum()
            unit_z=float(np.median(data["x"][ix,4]))
            expected*=1.+.45*np.clip((12.-unit_z)/7.,0,1)
            half_f=np.max(np.cumsum(pooled)/(np.arange(1,len(pooled)+1)+max(1.,expected)))
            threshold_old=np.clip(half_f,old_threshold,.53)
            threshold_new=np.clip(half_f+policy[4],new_threshold,.65)
        discard=ix[existing[ix]<threshold_old]
        limit=max(0,min(len(ix)-20,int(trim_cap*len(ix))))
        if len(discard)>limit:
            discard=discard[np.argsort(existing[discard],kind="stable")[:limit]]
        keep=np.setdiff1d(ix,discard,assume_unique=True)
        take=offered[extra[offered]>=threshold_new]
        if len(ix) and len(take):
            # At second boundaries two residual scans have separate occupancy masks.
            where=np.searchsorted(ticks[ix],t[take])
            left=ticks[ix[np.clip(where-1,0,len(ix)-1)]]
            right=ticks[ix[np.minimum(where,len(ix)-1)]]
            take=take[np.minimum(np.abs(t[take]-left),np.abs(t[take]-right))>24]
        if len(take):
            take=take[core.parallel.mixed.fast.b.within_unit_keep(
                t[take],extra[take],np.zeros(len(take),np.int32),24)]
            limit=max(5,int(add_cap*len(ix)))
            if len(take)>limit:
                take=take[np.argsort(-extra[take],kind="stable")[:limit]]
        trains[uid]=np.sort(np.r_[ticks[keep],t[take]])
        removed+=len(discard);added+=len(take)
    result=si.NumpySorting.from_unit_dict(trains,sorting.get_sampling_frequency())
    sorting.copy_metadata(result)
    return result,dict(removed=removed,added=added)


def refine(recording,sorting,white=None,*,workers=4,model_folder=None,work_folder=None):
    """Apply the frozen postprocessor to an aligned 30 kHz, single-segment sorting."""
    import json
    import joblib
    from time import perf_counter
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from vanillasort.engine._legacy.voltage_post import extract, V
    if recording.get_num_segments()!=1 or recording.get_sampling_frequency()!=30000:
        raise ValueError("This postprocessor expects one 30 kHz recording segment.")
    if sorting.get_num_segments()!=1 or sorting.get_sampling_frequency()!=30000:
        raise ValueError("The sorting must use the recording's segment and sample rate.")
    if white is not None and white.shape!=(recording.get_num_samples(),recording.get_num_channels()):
        raise ValueError("Whitened voltage and recording dimensions differ.")
    if not isinstance(workers,int) or workers<1:
        raise ValueError("workers must be a positive integer.")
    spikes=sorting.to_spike_vector()
    if not len(spikes):
        return sorting,dict(added=0,removed=0,joins=[],splits=[])
    ticks=spikes["sample_index"]
    if ticks[0]<0 or ticks[-1]>=recording.get_num_samples():
        raise ValueError("Sorting contains timestamps outside the recording.")
    model_folder=Path(model_folder) if model_folder else Path(__file__).parent
    freeze=json.loads((model_folder/"freeze.json").read_text(encoding="utf8"))
    with ExitStack() as stack,threadpool_limits(1):
        if white is None:
            temp=Path(stack.enter_context(TemporaryDirectory(dir=work_folder)))
            V.whiten_recording(recording,temp)
            white=np.load(temp/"whitened.npy",mmap_mode="r")
            stack.callback(white._mmap.close)
        audit={}
        if freeze["topology"]:
            from vanillasort.engine._legacy.topology import refine as refine_topology
            sorting,audit=refine_topology(white,recording,sorting,workers,
                                          spatial=freeze["topology"]=="spatial")
        if freeze["policy"] is None:
            return sorting,{**audit,"removed":0,"added":0}
        models=joblib.load(model_folder/freeze["model_file"])
        start=perf_counter()
        data=extract(white,recording,sorting,workers=workers)
        audit["extract_seconds"]=perf_counter()-start
        start=perf_counter()
        result,changes=apply(sorting,data,probabilities(data,models),freeze["policy"])
        audit["screen_seconds"]=perf_counter()-start
        return result,{**audit,**changes}
