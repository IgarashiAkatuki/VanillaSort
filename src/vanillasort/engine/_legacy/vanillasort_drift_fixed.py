"""Drift-aware VanillaSort for single-segment, 30 kHz SpikeInterface recordings.

Use sort_recording(recording, work_folder) or run this file with the input
recording folder and a new output directory. The trained checkpoint and frozen
baseline modules reside in the existing experiment root, which by default is
the parent of this file's directory. VANILLASORT_EXPERIMENT_ROOT overrides it.
All motion estimation and spike assignment use only voltage and probe geometry.
"""


# Recording interface and frozen VanillaSort backend

import os
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VANILLASORT_EXPERIMENT_ROOT", HERE.parent)).resolve()
from vanillasort.engine._legacy import assess as recovery
from vanillasort.engine._legacy import vanillasort_merge_validation_20261205 as merged
from spikeinterface.preprocessing.preprocessing_tools import get_spatial_interpolation_kernel

v = merged.v


def channel_groups(recording):
    """Keep physical shanks and user groups separate during spatial operations."""
    groups = recording.get_property('group')
    if groups is None:
        groups = np.zeros(recording.get_num_channels(), dtype=int)
    if recording.has_probe():
        contacts = recording.get_probegroup().to_numpy(complete=True)
        by_channel = {int(row['device_channel_indices']): row for row in contacts}
    else:
        by_channel = {}
    keys = {}
    for channel, group in enumerate(groups):
        key = [str(group)]
        if channel in by_channel:
            row = by_channel[channel]
            key.extend(str(row[k]) for k in ('probe_index', 'shank_ids') if k in row.dtype.names)
        keys.setdefault(tuple(key), []).append(channel)
    return [np.array(channels, dtype=int) for channels in keys.values()]


def physical(recording, start, stop, channels):
    ids = recording.channel_ids[channels]
    samples = recording.get_traces(start_frame=start, end_frame=stop, channel_ids=ids)
    if recording.has_scaleable_traces():
        return (np.asarray(samples, dtype='float32') * recording.get_channel_gains()[channels].astype('float32')
                + recording.get_channel_offsets()[channels].astype('float32'))
    return np.asarray(samples, dtype='float32')


def vertical_pitch(positions):
    differences = np.diff(np.unique(positions[:, 1]))
    return float(np.median(differences)) if differences.size else 0.


def spatial_kernel(positions, displacement, pitch):
    if np.max(np.abs(displacement)) < 1e-5:
        return np.eye(len(positions), dtype=np.float32)
    target = positions.copy()
    target[:, 1] += displacement
    return get_spatial_interpolation_kernel(positions, target, method='kriging', sigma_um=pitch,
                                            p=2, force_extrapolate=True, dtype='float32')


@contextmanager
def registered_recording(recording, estimates, work_folder):
    if not any(item['active'] for item in estimates):
        yield recording
        return
    fs = recording.get_sampling_frequency()
    frames, n_channels = recording.get_num_samples(), recording.get_num_channels()
    positions = np.asarray(recording.get_channel_locations(), dtype=float)
    shape = (frames, n_channels)
    work_folder = Path(work_folder)
    work_folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix='registration_', dir=work_folder) as temp:
        if frames * n_channels * 4 > 256 * 1024**2:
            values = np.memmap(Path(temp) / 'registered.f32', mode='w+', shape=shape, dtype='float32')
        else:
            values = np.empty(shape, dtype='float32')
        try:
            for item in estimates:
                channels = np.asarray(item['channels'], dtype=int)
                step = max(1, round(fs * .25)) if item['active'] else round(fs * 2)
                if item['active']:
                    geo = positions[channels]
                    times, motion = np.asarray(item['times']), np.asarray(item['motion_um'])
                    pitch = vertical_pitch(geo)
                    start_kernel = spatial_kernel(geo, np.interp(0., times, motion), pitch)
                for start in range(0, frames, step):
                    stop = min(start + step, frames)
                    raw = physical(recording, start, stop, channels)
                    if not item['active']:
                        values[start:stop, channels] = raw
                        continue
                    end_kernel = spatial_kernel(geo, np.interp(stop/fs, times, motion), pitch)
                    mapped = raw @ start_kernel
                    if not np.allclose(end_kernel, start_kernel, atol=1e-6, rtol=0):
                        mix = (np.arange(stop-start, dtype=np.float32) / (stop-start))[:, None]
                        mapped += (raw @ (end_kernel - start_kernel)) * mix
                    values[start:stop, channels] = mapped
                    start_kernel = end_kernel
            result = v.si.NumpyRecording(values, fs, channel_ids=recording.channel_ids)
            recording.copy_metadata(result)
            result.set_channel_gains(1.)
            result.set_channel_offsets(0.)
            yield result
        finally:
            if isinstance(values, np.memmap):
                values._mmap.close()


def baseline_backend(recording, work_folder, device='cuda', model_path=v.b.MODEL_PATH):
    """Run the frozen full pipeline, including per-event template recovery."""
    work_folder = Path(work_folder)
    initial, audit, events, stats = merged.sort_recording(recording, work_folder/'base',
                                                         device=device, model_path=model_path)
    _, patches = v.b.local_neighborhoods(recording, mode='dense')
    partitions = v.b.patch_partition_keys(recording, patches)
    cache = v.b.PreprocessingCache(recording, 0, audit['config'], audit['parameters']['profile'],
                                   work_folder/'recovery_cache', audit['parameters']['cache_memory_mb'])
    try:
        labels, keep, extra, _ = recovery.recover(events, stats, audit['quality_merge'], cache,
                                                 patches, partitions, recovery.PARAMETERS)
    finally:
        cache.close()
    sorting = v.sorting_from_events(events['samples'], labels, keep, recording.get_sampling_frequency())
    np.testing.assert_array_equal(initial.unit_ids, sorting.unit_ids)
    sorting.set_property('main_channel_id', initial.get_property('main_channel_id'))
    sorting.annotate(ground_truth_used=False, fixed_local_components=10, detector_threshold=.139)
    events.update(labels=labels, keep=keep)
    return sorting, dict(recovery_added=len(extra), anchor_local_units=audit['quality_merge']['anchor_local_units'],
                         detector_seconds=audit['detection_seconds'], owned=audit['owned_events_before_nms']), events


def estimate_recording(recording):
    geometry = np.asarray(recording.get_channel_locations(), dtype=float)
    if recording.get_num_segments()!=1 or not np.isclose(recording.get_sampling_frequency(),30000,atol=1,rtol=0):
        raise ValueError('This VanillaSort experiment supports one segment at 30 kHz.')
    return [estimate_group(recording, group, geometry[group], vertical_pitch(geometry[group]), physical)
            for group in channel_groups(recording)]


def sort_recording(recording, work_folder, *, device='cuda', model_path=v.b.MODEL_PATH):
    """Return (SpikeInterface sorting, audit, events). No GT or motion input."""
    work_folder=Path(work_folder)
    work_folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=8):
        started=time.perf_counter()
        estimates=estimate_recording(recording)
        estimate_seconds=time.perf_counter()-started
        with registered_recording(recording,estimates,work_folder) as corrected:
            initial,audit,events=baseline_backend(corrected, work_folder, device, model_path)
        refine_start=time.perf_counter()
        sorting=initial
        detail=[]
        if any(m['active'] for m in estimates) and initial.get_num_units():
            with normalized_signal(recording,work_folder,model_path) as signal:
                events,_,detail=refine(signal,recording,initial,estimates,device)
            sorting=v.sorting_from_events(events['samples'],events['labels'],events['keep'],
                                         recording.get_sampling_frequency())
            main={int(u):ch for item in detail for u,ch in zip(item['output_ids'],item['output_main_channel_indices'])}
            sorting.set_property('main_channel_id',recording.channel_ids[[main[int(u)] for u in sorting.unit_ids]])
        elapsed=time.perf_counter()-started
        sorting.annotate(ground_truth_used=False,fixed_local_components=10,detector_threshold=.139,
                         motion_tracking=bool(detail))
        audit.update(motion=estimates,estimate_seconds=estimate_seconds,registered_seed_units=initial.get_num_units(),
                     tracking=detail,tracking_seconds=time.perf_counter()-refine_start,full_sort_seconds=elapsed)
        return sorting,audit,events


# Voltage landmarks and displacement estimation

from scipy import sparse
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.sparse.linalg import lsqr
from scipy.spatial.distance import cdist


def localize(recording, channels, geometry, pitch, read_physical):
    fs = recording.get_sampling_frequency()
    n = recording.get_num_samples()
    half_ms = max(2, round(.0005*fs))
    radius = np.clip(3.2*pitch, 35., 100.)
    distance = cdist(geometry, geometry)
    nearby = distance <= radius
    sos = butter(3, [300., min(5000., .45*fs)], btype='bandpass', fs=fs, output='sos')
    # Calibrate once from small, distributed portions of the recording.
    noise_parts=[]
    width = min(n, round(.15*fs))
    if width < 50:
        return np.empty((0,5))
    for start in np.linspace(0, n-width, min(12,max(1,n//width))).astype(int):
        x = sosfiltfilt(sos, read_physical(recording,start,start+width,channels), axis=0)
        noise_parts.append(np.median(np.abs(x-np.median(x,axis=0)),axis=0)*1.4826)
    sigma = np.maximum(np.median(noise_parts,axis=0),1e-6)
    rows = []
    block, halo = round(2*fs), max(100,round(.01*fs))
    delta = np.arange(-half_ms,half_ms+1)
    for first in range(0,n,block):
        last=min(n,first+block)
        lo,hi=max(0,first-halo),min(n,last+halo)
        z=(sosfiltfilt(sos,read_physical(recording,lo,hi,channels),axis=0)/sigma).astype('float32')
        neg=-z
        envelope=maximum_filter1d(neg,size=11,axis=0,mode='nearest')
        for ch in range(len(channels)):
            times=find_peaks(neg[:,ch],height=6.,distance=half_ms)[0]
            times=times[(times>=max(half_ms,first-lo)) & (times<min(len(z)-half_ms,last-lo))]
            if not len(times):
                continue
            neighbors=np.flatnonzero(nearby[ch])
            strongest=envelope[times[:,None],neighbors].max(axis=1)
            times=times[neg[times,ch]>=strongest-1e-6]
            if not len(times):
                continue
            waves=z[(times[:,None]+delta)[...,None],neighbors]
            amplitude=np.maximum(np.ptp(waves,axis=1)-2.5,0.)**1.25
            com=amplitude@geometry[neighbors]/np.maximum(amplitude.sum(axis=1,keepdims=True),1e-8)
            peak=neg[times,ch]
            shape=(z[times+6,ch]-z[times-6,ch])/peak
            rows.append(np.column_stack(((times+lo)/fs,com[:,1],com[:,0],np.log(peak),shape)))
    return np.concatenate(rows) if rows else np.empty((0,5))


def profiles(events, edges, low_y, high_y, bin_um, pitch):
    count=len(edges)-1
    depth_bins=int(np.ceil((high_y-low_y)/bin_um))+1
    hist=np.zeros((count,depth_bins,8),np.float32)
    ibin=np.clip(np.searchsorted(edges,events[:,0],side='right')-1,0,count-1)
    depth=np.clip((events[:,1]-low_y)/bin_um,0,depth_bins-1.00001)
    left=depth.astype(int)
    frac=depth-left
    feats=np.stack((np.zeros(len(events),int), 1+(events[:,2]>np.median(events[:,2])).astype(int),
                    3+np.searchsorted(np.quantile(events[:,3],[.33,.67]),events[:,3]),
                    6+(events[:,4]>np.median(events[:,4])).astype(int)),axis=1)
    for f in feats.T:
        np.add.at(hist,(ibin,left,f),1-frac)
        np.add.at(hist,(ibin,left+1,f),frac)
    smoothed=gaussian_filter1d(hist,max(1.,.18*pitch/bin_um),axis=1,mode='constant')
    representation=np.sqrt(smoothed)
    representation-=gaussian_filter1d(representation,max(2.,pitch/bin_um),axis=1,mode='nearest')
    return representation,np.bincount(ibin,minlength=count)


def graph_pairs(n):
    if n<=80:
        return np.column_stack(np.triu_indices(n,1))
    # Bound memory on long recordings. Nearby bins prevent disconnected
    # epochs; repeated comparisons to distant landmarks prevent error buildup.
    landmarks=np.unique(np.linspace(0,n-1,20).astype(int))
    pairs=set()
    for i in range(n):
        for j in np.r_[landmarks,i+np.array([1,2,4,8,16,32])]:
            if j<n and j!=i:
                pairs.add((min(i,int(j)),max(i,int(j))))
    return np.asarray(sorted(pairs),int)


def align_profiles(data, counts, bin_um, pitch):
    n,depth,_=data.shape
    pairs=graph_pairs(n)
    max_lag=max(1,min(round(5*pitch/bin_um),depth//3))
    trim=max(1,round(.5*pitch/bin_um))
    lags=np.arange(-max_lag,max_lag+1)
    shifts=np.empty(len(pairs))
    corr=np.empty(len(pairs))
    for offset in range(0,len(pairs),128):
        group=pairs[offset:offset+128]
        a,b=data[group[:,0]],data[group[:,1]]
        scores=np.empty((len(group),len(lags)),np.float32)
        for col,k in enumerate(lags):
            low,high=trim+max(0,-k),depth-trim-max(0,k)
            u,w=a[:,low:high],b[:,low+k:high+k]
            dot=np.einsum('ijk,ijk->i',u,w)
            norm=np.sqrt(np.einsum('ijk,ijk->i',u,u)*np.einsum('ijk,ijk->i',w,w))
            scores[:,col]=dot/np.maximum(norm,1e-9)
        peak=scores.argmax(axis=1)
        rows=np.arange(len(group))
        y=scores[rows,peak]
        prev=scores[rows,np.maximum(0,peak-1)]
        nxt=scores[rows,np.minimum(len(lags)-1,peak+1)]
        denominator=2*(prev+nxt-2*y)
        sub=np.divide(prev-nxt,denominator,out=np.zeros_like(y),where=denominator<-1e-6)
        shifts[offset:offset+len(group)]=(lags[peak]+np.clip(sub,-.5,.5))*bin_um
        corr[offset:offset+len(group)]=y
    good=(corr>.28)&(counts[pairs[:,0]]>=20)&(counts[pairs[:,1]]>=20)
    i,j=pairs[good].T
    if len(i)<n//2:
        return np.zeros(n),dict(edges=int(len(i)),quality=0.)
    pair_rows=np.arange(len(i))
    G=sparse.csr_matrix((np.r_[-np.ones(len(i)),np.ones(len(i))],
                         (np.tile(pair_rows,2),np.r_[i,j])),shape=(len(i),n))
    D1=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csr')
    anchor=sparse.csr_matrix(([1.],([0],[0])),shape=(1,n))
    base=np.maximum(corr[good]-.2,.05)**2
    weights=base.copy()
    y=shifts[good]
    for _ in range(6):
        scale=np.sqrt(weights)
        A=sparse.vstack((G.multiply(scale[:,None]),.13*D1,anchor),format='csr')
        d=lsqr(A,np.r_[scale*y,np.zeros(n)],atol=2e-6,btol=2e-6,iter_lim=400)[0]
        residual=np.abs(G@d-y)
        cutoff=max(.13*pitch,1.5*np.median(residual))
        weights=base/np.maximum(1.,(residual/cutoff)**2)
    d=gaussian_filter1d(d,.55,mode='nearest')
    d-=np.median(d)
    return d,dict(edges=int(len(i)),quality=float(np.median(corr[good])),median_edge_error_um=float(np.median(residual)))


def estimate_group(recording, channels, coords, pitch, read_physical):
    duration=recording.get_num_samples()/recording.get_sampling_frequency()
    n=max(1,int(np.ceil(duration/2.)))
    edges=np.linspace(0,duration,n+1)
    times=(edges[:-1]+edges[1:])*.5
    result=dict(channels=channels,times=times,motion_um=np.zeros(n),active=False)
    if n<4 or len(np.unique(coords[:,1]))<5 or pitch<=0:
        return {**result,'reason':'insufficient depth or time support'}
    events=localize(recording,channels,coords,pitch,read_physical)
    result['landmarks']=len(events)
    if len(events)<max(200,40*n):
        return {**result,'reason':'insufficient spikes for registration'}
    bin_um=max(1.,pitch/10)
    bounds=(coords[:,1].min(),coords[:,1].max())
    def solve(part):
        h,counts=profiles(part,edges,*bounds,bin_um,pitch)
        return align_profiles(h,counts,bin_um,pitch)
    trajectory,fit=solve(events)
    result.update(motion_um=trajectory,fit=fit)
    if np.ptp(np.quantile(trajectory,[.05,.95])) < .4*pitch or fit['quality']<.35:
        return {**result,'reason':'motion below spatial resolution or weak registration'}
    p=np.random.default_rng(1337).permutation(len(events))
    left,left_fit=solve(events[p[::2]])
    right,right_fit=solve(events[p[1::2]])
    repeat_error=float(np.sqrt(np.mean(((left-right)-np.median(left-right))**2)))
    correlation=float(np.corrcoef(left,right)[0,1]) if min(np.std(left),np.std(right))>.01 else 0.
    active=(correlation>=.75 and repeat_error<=max(.35*pitch,.2*np.ptp(trajectory))
            and min(left_fit['quality'],right_fit['quality'])>=.28)
    # Put the most frequent fractional displacement on the contact grid. The
    # absolute reference is arbitrary; this reduces blur during stable epochs.
    phasor=np.mean(np.exp(2j*np.pi*trajectory/pitch))
    if abs(phasor)>.2:
        trajectory=trajectory-pitch*np.angle(phasor)/(2*np.pi)
    result.update(active=bool(active),motion_um=trajectory,half_registration_error_um=repeat_error,
                  half_registration_correlation=correlation,reason='registered' if active else 'independent halves disagree')
    return result


# Waveform modes and independent evidence for separating mixed units

from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks
from sklearn.cluster import HDBSCAN



def local_peaks(signal, channels, geometry, pitch, fs):
    local = cdist(geometry,geometry) <= np.clip(3.2*pitch,40.,100.)
    rows = []
    block = round(fs*2)
    for start in range(0,len(signal),block):
        end = min(start+block,len(signal))
        lo,hi = max(0,start-24), min(len(signal),end+24)
        voltage = -signal[lo:hi,channels]
        peak = maximum_filter1d(voltage, size=13, axis=0,mode='nearest')
        for ch, neighbors in enumerate(local):
            times = find_peaks(voltage[:,ch],height=4.5,distance=14)[0]
            times = times[(times>=start-lo)&(times<end-lo)]
            dominant = voltage[times,ch]>=peak[times][:,neighbors].max(axis=1)-1e-5
            times = times[dominant]+lo
            times = times[(times>=28)&(times<len(signal)-42)]
            if len(times):
                rows.append(np.column_stack((times,np.full(len(times),ch))))
    if not rows:
        return np.empty((0,2),int)
    points = np.concatenate(rows)
    return points[np.argsort(points[:,0],kind='stable')]


def waveform_features(signal, channels, geometry, motion, pitch, fs, points):
    t, strongest = points.T
    win = np.arange(-18,34)
    # Learn a common temporal basis from spatially isolated troughs.
    sample = np.linspace(0,len(t)-1,min(4500,len(t))).astype(int)
    trace = signal[t[sample,None]+win,channels[strongest[sample,None]]]
    trace = trace - trace.mean(axis=1,keepdims=True)
    trace /= np.maximum(1.,np.linalg.norm(trace,axis=1,keepdims=True))
    _, basis = np.linalg.eigh(trace.T@trace)
    basis = np.ascontiguousarray(basis[:,-5:][:,::-1])
    shift = np.interp(t/fs,motion['times'],motion['motion_um'])
    step = max(1.,pitch/12)
    states = np.rint(shift/step).astype(int)
    kernels = {s:spatial_kernel(geometry,s*step,pitch) for s in np.unique(states)}
    projected = np.empty((len(t),len(channels),len(basis.T)),np.float32)
    centers = np.empty((len(t),2),float)
    shape = np.empty((len(t),len(basis.T)),np.float32)
    amp = np.empty(len(t),np.float32)
    neighbors = cdist(geometry,geometry)<=3.4*pitch
    for start in range(0,len(t),384):
        ids = np.arange(start,min(start+384,len(t)))
        x = signal[(t[ids,None]+win)[...,None],channels].transpose(0,2,1)
        coeff = (x-x.mean(axis=2,keepdims=True))@basis
        top = coeff[np.arange(len(ids)),strongest[ids]]
        weights = np.maximum(0.,np.abs(coeff[:,:,0])-2.5)**1.5 * neighbors[strongest[ids]]
        centers[ids] = (weights@geometry)/np.maximum(weights.sum(axis=1,keepdims=True),1e-6)
        centers[ids,1] -= shift[ids]
        amp[ids] = np.linalg.norm(top,axis=1)
        shape[ids] = top/np.maximum(amp[ids,None],1.)
        for s in np.unique(states[ids]):
            mask = states[ids]==s
            projected[ids[mask]] = kernels[s].T@coeff[mask]
    return projected,centers,shape,amp


def discover(signal, channels, geometry, motion, pitch, fs):
    points = local_peaks(signal,channels,geometry,pitch,fs)
    if len(points)<100:
        return [],dict(native_peaks=len(points),waveform_modes=0)
    projected,centers,shape,amp = waveform_features(signal,channels,geometry,motion,pitch,fs,points)
    step = 3*pitch
    ymin = step*np.floor(centers[:,1].min()/step)
    groups = []
    for mid in np.arange(ymin,centers[:,1].max()+step,step):
        ids = np.flatnonzero(np.abs(centers[:,1]-mid)<=1.05*step)
        if len(ids)<90:
            continue
        if len(ids)>9500:
            ids=ids[np.linspace(0,len(ids)-1,9500).astype(int)]
        nearest = np.argsort(np.abs(geometry[:,1]-mid))[:min(14,len(channels))]
        vectors = projected[ids][:,nearest].reshape(len(ids),-1)
        vectors = vectors - np.median(vectors,axis=0)
        # Compress the range of amplitudes without removing spatial footprint
        # or temporal shape differences between nearby neurons.
        vectors /= np.sqrt(np.maximum(amp[ids,None],5.))
        eig, axes = np.linalg.eigh(vectors.T@vectors/len(ids))
        axes, eig = axes[:,-7:], eig[-7:]
        embedding = (vectors@axes)/np.maximum(eig,.25)**.3
        features = np.column_stack((embedding,
            (centers[ids,1]-mid)/(.35*pitch),centers[ids,0]/(.35*pitch),
            4*np.log(np.maximum(amp[ids],1.)),10*shape[ids,1:4]))
        modes = HDBSCAN(min_cluster_size=45,min_samples=12,cluster_selection_method='leaf',
                        allow_single_cluster=False,copy=False).fit_predict(features)
        for k in np.unique(modes[modes>=0]):
            subset=ids[modes==k]
            y=float(np.median(centers[subset,1]))
            if mid-step/2<=y<mid+step/2:
                groups.append(points[subset,0])
    return groups,dict(native_peaks=len(points),waveform_modes=len(groups))


def near_spikes(a,b,tolerance):
    indices=np.searchsorted(b,a)
    delta=np.minimum(np.abs(a-b[np.maximum(indices-1,0)]),np.abs(a-b[np.minimum(indices,len(b)-1)]))
    return delta<=tolerance


def improve_seeds(modes, initial, fs, frames):
    """Split mixed anchors only when two distinct modes fire in the same epochs."""
    from vanillasort.engine._legacy.vanillasort_merge_validation_20261205 import pair_count
    assignments=[[] for _ in initial]
    unmatched=[]
    edges=np.arange(0,frames+4*fs,4*fs)
    window=round(.0004*fs)
    for mode in modes:
        counts=np.array([near_spikes(mode,train,window).sum() for train in initial])
        best=int(np.argmax(counts))
        if counts[best]>=max(14,.40*len(mode)) and counts[best]>=.10*len(initial[best]):
            assignments[best].append(mode)
        elif counts[best]<.15*len(mode) and len(mode)>=90:
            unmatched.append(mode)
    outputs=[]
    splits=[]
    for i,(train,assigned) in enumerate(zip(initial,assignments)):
        selected=[]
        for mode in sorted(assigned,key=len,reverse=True):
            hist=np.histogram(mode,bins=edges)[0]/len(mode)
            for other in selected:
                overlap=np.minimum(hist,np.histogram(other,bins=edges)[0]/len(other)).sum()
                near=pair_count(mode,other,round(.00045*fs),round(.0017*fs))
                wide=pair_count(mode,other,round(.003*fs),round(.013*fs))
                if overlap<.45 or near<max(2,.25*.125*wide):
                    break
            else:
                selected.append(mode)
        if len(selected)>=2:
            outputs.extend(selected)
            splits.append(dict(seed=i,mode_counts=[len(x) for x in selected]))
        else:
            outputs.append(train)
    new=0
    for mode in sorted(unmatched,key=len,reverse=True):
        # A long-lag copy of a strong waveform is typically a filter sidelobe.
        # Check the distribution of nearest-neighbour lags for every source.
        duplicated=False
        for train in outputs:
            k=np.searchsorted(train,mode)
            earlier=mode-train[np.maximum(k-1,0)]
            later=mode-train[np.minimum(k,len(train)-1)]
            lag=np.where(np.abs(earlier)<np.abs(later),earlier,later)
            lag=lag[np.abs(lag)<=round(.003*fs)]
            if len(lag)>=.23*len(mode):
                counts=np.bincount(lag+round(.003*fs),minlength=2*round(.003*fs)+1)
                if np.convolve(counts,np.ones(9),'same').max()>=.23*len(mode):
                    duplicated=True
                    break
        if not duplicated and np.count_nonzero(np.diff(mode)<.0014*fs)<=max(2,.008*len(mode)):
            outputs.append(mode)
            new+=1
    return outputs,dict(mixed_seeds_split=splits,additional_modes=new)


def refractory_evidence(train,edges,fs):
    observed=np.count_nonzero((np.diff(train)>.0004*fs)&(np.diff(train)<.0017*fs))
    count=np.histogram(train,bins=edges)[0].astype(float)
    expected=np.sum(count*np.maximum(count-1,0)/np.diff(edges))*.0013*fs
    return observed,expected


def split_mixtures(signal,channels,geo,motion,seeds,pitch,fs):
    """Re-examine anchors with excess refractory violations at comparable motion states."""
    from sklearn.mixture import GaussianMixture
    edges=np.r_[np.arange(0,len(signal),round(4*fs)),len(signal)]
    outputs=[]
    decisions=[]
    for source,train in enumerate(seeds):
        observed,expected=refractory_evidence(train,edges,fs)
        if len(train)<220 or observed<max(6,.30*expected):
            outputs.append(train)
            continue
        times=train[(train>=30)&(train<len(signal)-43)]
        if len(times)>3500:
            times=times[np.linspace(0,len(times)-1,3500).astype(int)]
        central=signal[(times[:,None]+np.arange(-5,6))[...,None],channels]
        dominant=np.argsort(np.median(-central.min(axis=1),axis=0))[-min(9,len(channels)):]
        block=central[:,:,dominant]
        shifts,strongest=np.unravel_index(block.reshape(len(times),-1).argmin(axis=1),block.shape[1:])
        times=times+shifts-5
        points=np.column_stack((times,dominant[strongest]))
        features,centers,shape,amp=waveform_features(signal,channels,geo,motion,pitch,fs,points)
        selected=np.argsort(np.median(np.sum(features**2,axis=2),axis=0))[-min(12,len(channels)):]
        matrix=np.column_stack((features[:,selected,:3].reshape(len(times),-1),shape[:,1:4]*10,
                                centers[:,0]/3,centers[:,1]/3,amp))
        q=np.interp(times/fs,motion['times'],motion['motion_um'])
        states=np.rint(q/(pitch*.22)).astype(int)
        # Estimate all motion-specific medians against the original feature array.
        original=matrix.copy()
        for state in np.unique(states):
            mask=states==state
            nearest=np.argsort(np.abs(q-np.median(q[mask])),kind='stable')[:max(55,mask.sum())]
            matrix[mask]=original[mask]-np.median(original[nearest],axis=0)
        size=np.sum(matrix**2,axis=1)
        inner=size<=np.quantile(size,.94)
        eig,axes=np.linalg.eigh(matrix[inner].T@matrix[inner]/inner.sum())
        embedding=(matrix@axes[:,-6:])/np.maximum(eig[-6:],.10)**.5
        valid=np.all(np.abs(embedding)<5.,axis=1)
        x=embedding[valid]
        tv=times[valid]
        if len(x)<130:
            outputs.append(train)
            continue
        chosen=None
        base=GaussianMixture(1,reg_covar=.06,random_state=113).fit(x)
        lowest=base.bic(x)-30.
        for n in (2,3,4):
            if len(x)<n*65:
                continue
            model=GaussianMixture(n,reg_covar=.06,n_init=3,max_iter=120,random_state=113).fit(x)
            bic=model.bic(x)
            if bic>=lowest:
                continue
            probability=model.predict_proba(x)
            label=probability.argmax(axis=1)
            children=[np.sort(tv[(label==k)&(probability[:,k]>=.83)]) for k in range(n)]
            if min(map(len,children))<max(40,.09*len(x)) or sum(map(len,children))<.78*len(x):
                continue
            h=[np.histogram(t,bins=edges)[0]/len(t) for t in children]
            overlap=min(np.minimum(a,b).sum() for k,a in enumerate(h) for b in h[:k])
            if overlap<.39:
                continue
            obs,exp=np.sum([refractory_evidence(t,edges,fs) for t in children],axis=0)
            if (obs+.5)/max(1.,exp)>.74*(observed+.5)/max(1.,expected):
                continue
            chosen=children
            lowest=bic
        if chosen is not None:
            axis=np.asarray(motion['motion_um'])
            grid=np.linspace(axis.min(),axis.max(),max(3,1+int(np.ceil(np.ptp(axis)/(.25*pitch)))))
            bank,centers,_=template_bank(signal,chosen,channels,geo,motion,grid,fs,pitch)
            # Noise modes can improve mixture likelihood even within one true
            # train. Demand distinct median waveforms at comparable positions.
            distinct=True
            for i in range(len(chosen)):
                for j in range(i):
                    bridge=np.abs(centers[:,i]-grid)+np.abs(centers[:,j]-grid)
                    near=np.argsort(bridge,kind='stable')[:3]
                    cos,shape,ratio=np.median([aligned_similarity(bank[g,i],bank[g,j]) for g in near],axis=0)
                    if cos>=.975 and shape>=.977 and ratio<np.log(1.20):
                        distinct=False
            if not distinct:
                chosen=None
        if chosen is None:
            outputs.append(train)
        else:
            outputs.extend(chosen)
            decisions.append(dict(seed=source,children=[len(t) for t in chosen],refractory=observed,expected=expected))
    return outputs,decisions


# Position-dependent templates, tracking and joint fits

from numba import njit
from scipy.signal.windows import tukey
import torch
import torch.nn.functional as F

from vanillasort.engine._legacy.vanillasort_merge_validation_20261205 import pair_count

BEFORE, AFTER = 24, 40
WIDTH = BEFORE + AFTER


@contextmanager
def normalized_signal(recording, folder, model_path):
    """Use physical, zero-phase D1 traces. Long recordings use a disk scratch array."""
    config,_=v.b.resolve_model(model_path=model_path)
    fs=recording.get_sampling_frequency()
    shape=(recording.get_num_samples(),recording.get_num_channels())
    with tempfile.TemporaryDirectory(prefix='tracking_',dir=folder) as temp:
        if np.prod(shape)*4>256*1024**2:
            data=np.memmap(Path(temp)/'physical.f32',dtype='float32',mode='w+',shape=shape)
        else:
            data=np.empty(shape,'float32')
        try:
            for first in range(0,shape[1],4):
                channels=np.arange(first,min(first+4,shape[1]))
                raw=physical(recording,0,shape[0],channels)
                filtered=v.b.pipeline.filtered_signal(raw,fs,config['profiles']['d1']['filter'])
                data[:,channels]=v.b.pipeline.normalize(filtered)[0]
            yield data
        finally:
            if isinstance(data,np.memmap):
                data._mmap.close()


def median_template(signal, times, channels):
    pad=6
    valid=times[(times>=BEFORE+pad)&(times+AFTER+pad<=len(signal))]
    if not len(valid):
        return np.zeros((WIDTH,len(channels)),np.float32),(.6,1.5)
    x=signal[(valid[:,None]+np.arange(-BEFORE-pad,AFTER+pad))[...,None],channels].copy()
    x-=x.mean(axis=1,keepdims=True)
    seed=np.median(x,axis=0)
    offset=int(np.argmax(np.max(np.abs(seed[BEFORE+pad-4:BEFORE+pad+5]),axis=1)))-4+pad
    ref=seed[offset:offset+WIDTH]
    top=np.argsort(np.sum(ref**2,axis=0))[-min(4,len(channels)):]
    local=np.ascontiguousarray(x[:,:,top])
    target=np.ascontiguousarray(ref[:,top]).ravel()
    # Sub-sample detector jitter is left in the median; integer alignment here
    # avoids blurring troughs when the detector timestamp varies by a few samples.
    dots=np.column_stack([local[:,i:i+WIDTH].reshape(len(x),-1)@target for i in range(2*pad+1)])
    best=dots.argmax(axis=1)
    aligned=x[np.arange(len(x))[:,None],best[:,None]+np.arange(WIDTH)]
    template=np.median(aligned,axis=0)
    template-=template.mean(axis=0,keepdims=True)
    template = (template*tukey(WIDTH,.18).astype('float32')[:,None]).astype('float32')
    selected=sparse_template(template)
    amplitudes=np.einsum('ntc,tc->n',aligned,selected)/max(1e-8,float(np.sum(selected**2)))
    center=np.median(amplitudes)
    spread=max(.13,3.2*1.4826*np.median(np.abs(amplitudes-center)))
    return template,(np.clip(center-spread,.52,.9),np.clip(center+spread,1.12,1.8))


def sparse_template(template, dense=False):
    if dense:
        # Preserve spatially broad spikes during subtraction. A small temporal
        # subspace reduces noise in the medians on the distant contacts.
        left,values,right=np.linalg.svd(template,full_matrices=False)
        rank=min(4,len(values))
        template=(left[:,:rank]*values[:rank])@right[:rank]
    power=np.sum(template**2,axis=0)
    selected=np.argsort(-power)[:min(48 if dense else 12,len(power))]
    keep=np.zeros(len(power),bool)
    keep[selected]=power[selected]>=(.0005 if dense else .012)*max(float(power.max()),1e-10)
    return template*keep[None,:]


def template_bank(signal, trains, channels, geometry, motion, grid, fs, pitch, dense=False):
    n_units=len(trains)
    out=np.zeros((len(grid),n_units,WIDTH,len(channels)),np.float32)
    centers=np.zeros((len(grid),n_units))
    bounds=np.zeros((len(grid),n_units,2),np.float32)
    for i,spikes in enumerate(trains):
        positions=np.interp(spikes/fs,motion['times'],motion['motion_um'])
        for g,q in enumerate(grid):
            distances=np.abs(positions-q)
            # Use temporally spread seeds when an entire plateau is at one position.
            width=max(.17*pitch,np.partition(distances,min(47,len(spikes)-1))[min(47,len(spikes)-1)]+1e-8)
            selected=np.flatnonzero(distances<=width)
            if len(selected)>160:
                selected=selected[np.linspace(0,len(selected)-1,160).astype(int)]
            src=float(np.median(positions[selected]))
            template,bounds[g,i]=median_template(signal,spikes[selected],channels)
            if abs(q-src)>.05:
                template=template@spatial_kernel(geometry,src-q,pitch)
            out[g,i]=sparse_template(template,dense)
            centers[g,i]=src
    return out,centers,bounds


def aligned_similarity(a,b):
    norm_a=max(float(np.linalg.norm(a)),1e-9)
    norm_b=max(float(np.linalg.norm(b)),1e-9)
    na=np.sum(a*a,axis=0)
    nb=np.sum(b*b,axis=0)
    ch=int(np.argmax(na/norm_a**2+nb/norm_b**2))
    best=-1.
    for d in range(-3,4):
        left=a[max(0,d):min(WIDTH,WIDTH+d)]
        right=b[max(0,-d):min(WIDTH,WIDTH-d)]
        cos=float(np.sum(left*right))/(norm_a*norm_b)
        if cos>best:
            best=cos
            x,y=left[:,ch],right[:,ch]
            shape=float(x@y)/max(float(np.linalg.norm(x)*np.linalg.norm(y)),1e-10)
    return best,shape,abs(np.log(norm_a/norm_b))


def link_fragments(bank, centers, grid, trains, pitch, fs, total_frames):
    n=len(trains)
    time_edges=np.arange(0,total_frames+3*fs,3*fs)
    hist=np.array([np.histogram(train,bins=time_edges)[0]/len(train) for train in trains])
    agreements=np.zeros((n,n),bool)
    proposals=[]
    tentative=[]
    affinity=np.full((n,n),-np.inf)
    for i in range(n):
        for j in range(i):
            overlap=float(np.minimum(hist[i],hist[j]).sum())
            near=np.abs(centers[:,i]-grid)+np.abs(centers[:,j]-grid)
            use=np.argsort(near,kind='stable')[:min(3,len(grid))]
            if float(np.median(near[use]))>1.3*pitch:
                continue
            cos,shape,ratio=np.median([aligned_similarity(bank[g,i],bank[g,j]) for g in use],axis=0)
            affinity[i,j]=affinity[j,i]=cos+.05*shape-.16*ratio
            if cos<.91 or shape<.955 or ratio>np.log(1.65):
                continue
            # A large excess of coincidences in the physiological refractory
            # interval is evidence against stitching, even for similar shapes.
            short=pair_count(trains[i],trains[j],round(.0004*fs),round(.0016*fs))
            outer=pair_count(trains[i],trains[j],round(.004*fs),round(.016*fs))
            expected=.1*outer
            if short>=max(3.,.5*expected):
                continue
            complementary=(overlap<=.46 and cos>=.943 and shape>=.983)
            refractory=(expected>=3. and short<=.2*expected and cos>=.98 and ratio<np.log(1.45))
            bridge=np.median(near[use])/pitch
            continuation=(overlap<.23 and cos>=.962 and shape>=.970 and ratio<np.log(1.42) and bridge<.85)
            weak_pair=(overlap>=.50 and short==0 and expected>=1.7 and ratio<np.log(1.22) and bridge<.36)
            if complementary or refractory or continuation or weak_pair:
                details=dict(cosine=cos,shape=shape,log_amplitude_ratio=ratio,temporal_overlap=overlap,
                             short=short,expected=expected)
                score=cos+.025*shape-.06*ratio-.025*overlap
                if not (complementary or refractory):
                    tentative.append((score,i,j,details))
                    continue
                agreements[i,j]=agreements[j,i]=True
                proposals.append((score,i,j,details))
    for candidate in tentative:
        _,i,j,_=candidate
        others=np.ones(n,bool)
        others[[i,j]]=False
        if not others.any() or affinity[i,j]>=max(affinity[i,others].max(),affinity[j,others].max())+.025:
            agreements[i,j]=agreements[j,i]=True
            proposals.append(candidate)
    groups=[[i] for i in range(n)]
    links=[]
    for _,i,j,evidence in sorted(proposals,reverse=True):
        a=next(g for g in groups if i in g)
        b=next(g for g in groups if j in g)
        if a is b or not all(agreements[u,w] for u in a for w in b):
            continue
        a.extend(b)
        groups.remove(b)
        links.append(dict(local_pair=[i,j],**evidence))
    return [sorted(g) for g in groups],links


@njit(cache=False)
def subtract_candidates(residual, templates, support, support_size, quality_channels, energy, noise, bounds,
                        ordered_t, ordered_u, occupied, refractory, z_threshold):
    times=np.empty(len(ordered_t),np.int64)
    units=np.empty(len(ordered_t),np.int32)
    confidence=np.empty(len(ordered_t),np.float32)
    used=0
    for k in range(len(ordered_t)):
        t,u=ordered_t[k],ordered_u[k]
        if occupied[t,u]:
            continue
        best_t=t
        dot_best=0.
        for shift in range(-2,3):
            start=t+shift-BEFORE
            if start<0 or start+WIDTH>len(residual) or occupied[t+shift,u]:
                continue
            dot=0.
            for it in range(WIDTH):
                for j in range(support_size[u]):
                    ch=support[u,j]
                    dot+=residual[start+it,ch]*templates[u,it,ch]
            if dot>dot_best:
                dot_best=dot
                best_t=t+shift
        amplitude=dot_best/max(energy[u],1e-8)
        if amplitude<bounds[u,0] or amplitude>bounds[u,1] or dot_best<z_threshold*noise[u]:
            continue
        obs_energy=0.
        qdot=0.
        qt_energy=0.
        start=best_t-BEFORE
        for it in range(WIDTH):
            for j in range(quality_channels.shape[1]):
                ch=quality_channels[u,j]
                value=residual[start+it,ch]
                pattern=templates[u,it,ch]
                obs_energy+=value*value
                qdot+=value*pattern
                qt_energy+=pattern*pattern
        denom=np.sqrt(max(obs_energy-WIDTH*quality_channels.shape[1],.2*qt_energy)*qt_energy)
        if qdot<.79*max(denom,1e-8):
            continue
        for it in range(WIDTH):
            for j in range(support_size[u]):
                ch=support[u,j]
                residual[start+it,ch]-=amplitude*templates[u,it,ch]
        for j in range(max(0,best_t-refractory),min(len(residual),best_t+refractory+1)):
            occupied[j,u]=True
        times[used]=best_t
        units[used]=u
        confidence[used]=dot_best/noise[u]
        used+=1
    return times[:used],units[:used],confidence[:used]


def correlations(values,kernels,device):
    x=torch.from_numpy(np.ascontiguousarray(values.T))[None].to(device)
    with torch.inference_mode():
        return F.conv1d(F.pad(x,(BEFORE,AFTER-1)),kernels)[0].T.contiguous().cpu().numpy()


def fit_continuous(signal,channels,grid,bank,bounds,motion,fs,device):
    n_units=bank.shape[1]
    parts=[]
    # The halo permits subtraction of neighbouring spikes on either side of a block.
    step=max(1,round(.5*fs))
    halo=2*WIDTH
    for first in range(0,len(signal),step):
        stop=min(len(signal),first+step)
        lo=max(0,first-halo)
        hi=min(len(signal),stop+halo)
        values=np.array(signal[lo:hi,channels],order='C',copy=True)
        q=np.interp((first+stop)/(2*fs),motion['times'],motion['motion_um'])
        upper=int(np.clip(np.searchsorted(grid,q),1,len(grid)-1))
        frac=float(np.clip((q-grid[upper-1])/(grid[upper]-grid[upper-1]),0.,1.))
        templates=np.ascontiguousarray(bank[upper-1]*(1-frac)+bank[upper]*frac)
        limits=bounds[upper-1]*(1-frac)+bounds[upper]*frac
        powers=np.sum(templates**2,axis=1)
        top=np.argsort(-powers,axis=1).astype(np.int32)
        sizes=(powers>0).sum(axis=1).astype(np.int32)
        energy=np.maximum(powers.sum(axis=1),1e-8)
        quality=np.ascontiguousarray(top[:,:min(4,len(channels))])
        kernels=torch.from_numpy(np.ascontiguousarray(templates.transpose(0,2,1))).to(device)
        occupied=np.zeros((len(values),n_units),bool)
        for pass_index in range(2):
            dots=correlations(values,kernels,device)
            if pass_index==0:
                sampled=dots[::5]
                noise=np.maximum(1e-3,1.4826*np.median(np.abs(sampled-np.median(sampled,axis=0)),axis=0))
            gate=np.maximum(4.5*noise,.44*energy)
            maxima=maximum_filter1d(dots,size=9,axis=0,mode='nearest')
            tt,uu=np.where((dots==maxima)&(dots>=gate)&~occupied)
            bounded=np.clip(dots[tt,uu]/energy[uu],limits[uu,0],limits[uu,1])
            score=bounded*(2*dots[tt,uu]-bounded*energy[uu])
            score-=(bounded-1)**2*energy[uu]*.2
            order=np.argsort(-score,kind='stable')
            # First pass across the original signal, second on the residual
            # exposes spikes that were initially hidden by larger events.
            t,u,s=subtract_candidates(values,templates,top,sizes,quality,energy,noise,limits,tt[order],uu[order],
                                      occupied,12,5.75 if pass_index==0 else 6.)
            global_t=t+lo
            use=(global_t>=first)&(global_t<stop)
            parts.append((global_t[use],u[use],s[use]))
    tt,uu,ss=[np.concatenate(col) for col in zip(*parts)]
    keep=v.b.within_unit_keep(tt,ss,uu,12)
    return tt[keep],uu[keep],ss[keep]


def resolve_duplicates(signal,channels,grid,bank,bounds,motion,fs,parts,seeds):
    """Fit both templates together for pairs with an excess of time-locked events."""
    counts=[]
    ordered=[]
    supported=[]
    for (ts,scores),seed in zip(parts,seeds):
        order=np.argsort(ts,kind='stable')
        ts,scores=ts[order],scores[order]
        keep=v.b.within_unit_keep(ts,scores,np.zeros(len(ts),int),12)
        ordered.append((ts[keep],scores[keep]))
        supported.append(near_spikes(ts[keep],seed,12))
    masks=[np.ones(len(t),bool) for t,_ in ordered]
    margin=round(.0011*fs)
    for i,(a,_) in enumerate(ordered):
        if not len(a):
            continue
        for j,(b,_) in enumerate(ordered[:i]):
            if not len(b):
                continue
            k=np.searchsorted(b,a)
            before,after=np.maximum(k-1,0),np.minimum(k,len(b)-1)
            closest=np.where(np.abs(a-b[before])<np.abs(a-b[after]),before,after)
            lag=a-b[closest]
            close=np.abs(lag)<=margin
            threshold=max(15,.12*min(len(a),len(b)),5*(len(a)*len(b))*9/len(signal))
            if close.sum()<threshold:
                continue
            hist=np.bincount(lag[close]+margin,minlength=2*margin+1)
            smooth=np.convolve(hist,np.ones(9),'same')
            if smooth.max()<threshold:
                continue
            peak=int(smooth.argmax())-margin
            ai=np.flatnonzero(np.abs(lag-peak)<=5)
            bj=closest[ai]
            seed_a,seed_b=supported[i][ai],supported[j][bj]
            imbalance=seed_b.mean()-seed_a.mean()
            removed=[0,0]
            for ia,ib,has_a,has_b in zip(ai,bj,seed_a,seed_b):
                if has_a and has_b:
                    continue
                ta,tb=a[ia],b[ib]
                if min(ta,tb)<BEFORE or max(ta,tb)+AFTER>len(signal):
                    continue
                pos=np.interp((ta+tb)/(2*fs),motion['times'],motion['motion_um'])
                g=int(np.abs(grid-pos).argmin())
                A,B=bank[g,i],bank[g,j]
                delta=int(ta-tb)
                cross=float(np.sum(A[max(0,-delta):min(WIDTH,WIDTH-delta)]*
                                   B[max(0,delta):min(WIDTH,WIDTH+delta)]))
                aa,bb=float(np.sum(A*A)),float(np.sum(B*B))
                det=aa*bb-cross*cross
                if det<.03*aa*bb or min(aa,bb)<1e-8:
                    continue
                ya=float(np.sum(signal[ta-BEFORE:ta+AFTER,channels]*A))
                yb=float(np.sum(signal[tb-BEFORE:tb+AFTER,channels]*B))
                fit_a=(bb*ya-cross*yb)/det
                fit_b=(aa*yb-cross*ya)/det
                reject_a=fit_a<.72*bounds[g,i,0] or (imbalance>.45 and bb>3*aa and fit_a<bounds[g,i,0])
                reject_b=fit_b<.72*bounds[g,j,0] or (imbalance<-.45 and aa>3*bb and fit_b<bounds[g,j,0])
                if reject_a and not has_a and fit_b>=.72*bounds[g,j,0] and masks[i][ia]:
                    masks[i][ia]=False
                    removed[0]+=1
                elif reject_b and not has_b and fit_a>=.72*bounds[g,i,0] and masks[j][ib]:
                    masks[j][ib]=False
                    removed[1]+=1
            if sum(removed):
                counts.append(dict(pair=[i,j],lag_samples=peak,checked=len(ai),removed=removed))
    return [(t[keep],s[keep]) for (t,s),keep in zip(ordered,masks)],counts


def refine(signal, recording, initial, motion_estimates, device='cuda', find_modes=True):
    fs=recording.get_sampling_frequency()
    geometry=recording.get_channel_locations()
    main=recording.ids_to_indices(initial.get_property('main_channel_id'))
    event_parts=[]
    link_parts=[]
    audits=[]
    next_id=0
    next_link_id=0
    for motion in motion_estimates:
        channels=np.asarray(motion['channels'],int)
        membership=np.flatnonzero(np.isin(main,channels))
        if not len(membership):
            continue
        units=initial.unit_ids[membership]
        trains=[initial.get_unit_spike_train(u) for u in units]
        if not motion['active']:
            for train in trains:
                row=(train,np.full(len(train),next_id,np.int64),np.ones(len(train),np.float32))
                event_parts.append(row)
                link_parts.append((train,np.full(len(train),next_link_id,np.int64),row[2]))
                next_id+=1
                next_link_id+=1
            audits.append(dict(channels=channels,active=False,output_ids=list(range(next_id-len(trains),next_id)),
                               output_main_channel_indices=main[membership]))
            continue
        geo=geometry[channels]
        pitch=vertical_pitch(geo)
        discovery_info={}
        trajectory=motion['motion_um']
        span=np.ptp(trajectory)
        grid=np.linspace(min(trajectory),max(trajectory),max(3,1+int(np.ceil(span/(pitch*.25)))))
        bank,centers,bounds=template_bank(signal,trains,channels,geo,motion,grid,fs,pitch)
        groups,links=link_fragments(bank,centers,grid,trains,pitch,fs,len(signal))
        pooled=[np.sort(np.concatenate([trains[i] for i in g])) for g in groups]
        for u,train in enumerate(pooled):
            scores=np.ones(len(train),np.float32)
            keep=v.b.within_unit_keep(train,scores,np.zeros(len(train),int),12)
            pooled[u]=train[keep]
            link_parts.append((train[keep],np.full(keep.sum(),next_link_id+u,np.int64),scores[keep]))
        next_link_id+=len(pooled)
        if find_modes:
            modes,discovery_info=discover(signal,channels,geo,motion,pitch,fs)
            pooled,changes=improve_seeds(modes,pooled,fs,len(signal))
            discovery_info.update(changes)
            pooled,discovery_info['refractory_seed_splits']=split_mixtures(signal,channels,geo,motion,pooled,pitch,fs)
        bank,_,bounds=template_bank(signal,pooled,channels,geo,motion,grid,fs,pitch,dense=True)
        ts,labels,scores=fit_continuous(signal,channels,grid,bank,bounds,motion,fs,device)
        predictions=[]
        for u,train in enumerate(pooled):
            ids=np.flatnonzero(labels==u)
            order=np.argsort(ts[ids],kind='stable')
            ids=ids[order]
            matched=near_spikes(train,ts[ids],12) if len(ids) else np.zeros(len(train),bool)
            if matched.mean()<.48:
                predictions.append((train,np.ones(len(train),np.float32)))
            else:
                missed=train[~matched]
                predictions.append((np.r_[ts[ids],missed],np.r_[scores[ids],np.ones(len(missed),np.float32)]))
        predictions,duplicates=resolve_duplicates(signal,channels,grid,bank,bounds,motion,fs,predictions,pooled)
        for u,(times,confidence) in enumerate(predictions):
            event_parts.append((times,np.full(len(times),next_id+u),confidence))
        main_indices=channels[np.sum(bank**2,axis=(0,2)).argmax(axis=1)]
        audits.append(dict(channels=channels,active=True,initial_unit_ids=units,discovery=discovery_info,
                           groups=groups,links=links,grid_um=grid,coincident_evidence=duplicates,
                           output_ids=list(range(next_id,next_id+len(pooled))),
                           output_main_channel_indices=main_indices))
        next_id+=len(pooled)
    def pack(parts):
        if parts:
            ts,labels,scores=[np.concatenate(col) for col in zip(*parts)]
        else:
            ts,labels,scores=np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.float32)
        order=np.argsort(ts,kind='stable')
        ts,labels,scores=ts[order],labels[order],scores[order]
        keep=v.b.within_unit_keep(ts,scores,labels,12) if len(ts) else np.empty(0,bool)
        return dict(samples=ts,labels=labels,scores=scores,keep=keep)
    return pack(event_parts),pack(link_parts),audits


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Run the drift-aware VanillaSort experiment on a SpikeInterface recording.')
    parser.add_argument('recording',type=Path,help='SpikeInterface recording folder')
    parser.add_argument('output',type=Path,help='New output directory')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    recording=v.si.load(args.recording)
    result,audit,_=sort_recording(recording,args.output/'work',device=args.device)
    result.save(folder=args.output/'sorting')
    v.b.write_json(args.output/'audit.json',audit)
