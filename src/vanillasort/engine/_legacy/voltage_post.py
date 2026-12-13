"""Re-score assigned spikes and residual peaks using the final sorting's local templates."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys

import numpy as np
import psutil
from numba import njit
from scipy.ndimage import maximum_filter1d
from threadpoolctl import threadpool_limits

try:
    from vanillasort.engine._legacy import vanillasort_pipeline as core
except ModuleNotFoundError:
    from vanillasort.engine._legacy import vanillasort_pipeline as core

V = core.parallel.voltage
N_SIGNAL = 19


@njit(cache=True, nogil=True)
def _describe(residual, h, channels, rank, power, sigma, rep, times, units, restore, shifts):
    features = np.zeros((len(times), N_SIGNAL), np.float32)
    for i in range(len(times)):
        u = units[i]
        tick = times[i] + shifts[i]
        if tick < 18 or tick + 29 > len(residual):
            continue
        energy = np.zeros(7)
        dots = np.zeros(7)
        noise_power = 0.
        total_dot = 0.
        peak_wave = np.zeros(47)
        peak_template = np.zeros(47)
        for j in range(channels.shape[1]):
            col = rank[u, j]
            dot = 0.
            sq = 0.
            for k in range(47):
                v = h[u,k,col]
                obs = residual[tick - 18 + k,channels[u,col]] + restore[i]*v
                dot += v*obs
                sq += v*v
                if j < 8:
                    section = 4 if k < 15 else (5 if k < 26 else 6)
                    dots[section] += v*obs
                    energy[section] += v*v
                    noise_power += obs*obs
                if j == 0:
                    peak_wave[k] = obs
                    peak_template[k] = v
            total_dot += dot
            if j < 8:
                sect = 0 if j == 0 else (1 if j < 3 else (2 if j < 5 else 3))
                dots[sect] += dot
                energy[sect] += sq
        a = total_dot/power[u]
        e = max(1e-5,energy[:4].sum())
        cross = dots[:4].sum()
        features[i,0] = a
        features[i,1] = total_dot/sigma[u]
        features[i,2] = cross/np.sqrt(e*max(noise_power-0.85*47*min(8,channels.shape[1]),.2*e))
        features[i,3] = rep[u]
        features[i,4] = power[u]/sigma[u]
        for j in range(7):
            # Shrink evidence from a spatial or temporal part with little template energy.
            features[i,5+j] = (dots[j]+.04*e*a)/(energy[j]+.04*e)
        low = np.argmin(peak_template)
        high = np.argmax(peak_template)
        features[i,12] = (peak_wave[high]-peak_wave[low])/max(1.,peak_template[high]-peak_template[low])
        features[i,13] = abs(np.argmin(peak_wave[6:35])+6-low)
        features[i,14] = -peak_template[low]
        features[i,15] = peak_template[high]/max(.5,-peak_template[low])
        features[i,16] = energy[0]/e
        features[i,17] = low - 18
        features[i,18] = (noise_power-2*a*cross+a*a*e)/(47*min(8,channels.shape[1]))
    return features


@njit(cache=True, nogil=True)
def _occupy(occupied,t,u):
    for i in range(len(t)):
        occupied[max(0,t[i]-24):min(len(occupied),t[i]+25),u[i]]=True


def _block(signal, grid, ticks, units, first):
    _, centers, channels, banks, reps = grid
    end = min(first+30000,len(signal))
    lo, hi = max(0,first-96), min(len(signal),end+96)
    center = (first+end)//2
    left = int(np.clip(np.searchsorted(centers,center)-1,0,len(centers)-1))
    right = min(left+1,len(centers)-1)
    frac = np.clip((center-centers[left])/max(1,centers[right]-centers[left]),0,1)
    h = np.ascontiguousarray((1-frac)*banks[left]+frac*banks[right], dtype=np.float32)
    rep = np.asarray((1-frac)*reps[left]+frac*reps[right],np.float32)
    e = (h*h).sum(axis=1)
    power = np.maximum(e.sum(axis=1),1e-4)
    rank = np.argsort(-e,axis=1,kind="stable").astype(np.int32)
    a,b = np.searchsorted(ticks,[lo,hi])
    t,u = ticks[a:b]-lo,units[a:b]
    signal_part = np.array(signal[lo:hi],np.float32,order="C",copy=True)
    amps,lags = core.parallel._fit_voltage(signal_part,h,channels,power,rep,t,u,
                                           np.argsort(-power[u],kind="stable"))
    scores = V.projected_scores(signal_part,h,channels)
    sigma = np.maximum(.01,V.mad(scores[::11]))
    interior = (t+lo>=first)&(t+lo<end)
    existing = _describe(signal_part,h,channels,rank,power,sigma,rep,t[interior],u[interior],
                         amps[interior],lags[interior])
    possible = (scores>=np.maximum(3.9*sigma,.34*power)) & (scores==maximum_filter1d(scores,7,axis=0,mode="nearest"))
    possible[:,rep<.5] = False
    occupied = np.zeros_like(possible)
    _occupy(occupied,t,u)
    ix,iu = np.nonzero(possible & ~occupied)
    priority = np.argsort(-scores[ix,iu]/sigma[iu],kind="stable")
    del scores,possible
    nt,nu,ef = core.parallel._find_voltage(signal_part.copy(),h,channels,rank,power,sigma,rep,
                                           ix[priority],iu[priority],occupied)
    keep = (nt+lo>=first)&(nt+lo<end)
    nt,nu,ef = nt[keep],nu[keep],ef[keep]
    novel = _describe(signal_part,h,channels,rank,power,sigma,rep,nt,nu,
                      np.zeros(len(nt),np.float32),np.zeros(len(nt),np.int32))
    return existing,nt+lo,nu,novel,ef


def _train_context(t,u,trains,original,n,refs):
    out = np.zeros((len(t),10),np.float32)
    for unit, train in enumerate(trains):
        indices = np.flatnonzero(u==unit)
        if not len(indices):
            continue
        ticks = t[indices]
        if not len(train):
            continue
        ix = np.searchsorted(train,ticks)
        prev = np.maximum(ix-1,0)
        nxt = np.minimum(ix + int(original),len(train)-1)
        dl = np.where(ix>0,ticks-train[prev],30000)
        dr = np.where(ix+int(original)<len(train),train[nxt]-ticks,30000)
        rate = len(train)/(n/30000)
        window = np.searchsorted(train,ticks+15000)-np.searchsorted(train,ticks-15000)
        out[indices,0] = np.log1p(np.minimum(dl,dr))
        out[indices,1] = np.log1p(np.maximum(dl,dr))
        out[indices,2] = np.log1p(rate)
        out[indices,3] = (window-int(original))/(1+rate)
        out[indices,4] = np.mean(np.diff(train)<45) if len(train)>1 else 0.
        out[indices,5:] = refs[unit]
    return out


def extract(signal,recording,sorting,workers=4):
    """Return observation features in input spike order and residual peak coordinates."""
    if recording.get_num_segments()!=1 or recording.get_sampling_frequency()!=30000:
        raise ValueError("A single 30 kHz segment is required.")
    if signal.shape!=(recording.get_num_samples(),recording.get_num_channels()):
        raise ValueError("Whitened voltage and recording dimensions differ.")
    if sorting.get_num_segments()!=1 or sorting.get_sampling_frequency()!=30000:
        raise ValueError("Sorting and recording must be aligned.")
    v=sorting.to_spike_vector()
    ticks=np.ascontiguousarray(v["sample_index"]);units=np.ascontiguousarray(v["unit_index"])
    if len(ticks) and (ticks[0]<0 or ticks[-1]>=len(signal)):
        raise ValueError("Sorting contains timestamps outside the recording.")
    if not len(ticks):
        return dict(x=np.empty((0,29),np.float32),nx=np.empty((0,29),np.float32),
                    t=ticks.copy(),u=units.astype(np.int32),raw=np.empty((0,5),np.float32))
    bytes_per_block=(30000+192)*(85*len(sorting.unit_ids)+16*signal.shape[1])
    lanes=max(1,min(workers,(len(signal)+29999)//30000,psutil.virtual_memory().available//(3*bytes_per_block)))
    with threadpool_limits(1),ThreadPoolExecutor(lanes) as pool:
        grid=core.parallel._voltage_grid(signal,recording,sorting,pool,lanes)
        blocks=list(pool.map(partial(_block,signal,grid,ticks,units),range(0,len(signal),30000)))
    existing,t,u,novel,raw = (np.concatenate(part) for part in zip(*blocks))
    assert len(existing)==len(v)
    refs=np.zeros((len(grid[0]),5),np.float32)
    for k in range(len(refs)):
        local=existing[units==k]
        if len(local):
            refs[k]=[np.median(local[:,0]),np.quantile(local[:,0],.2),np.median(local[:,2]),
                     np.median(local[:,3]),np.mean((local[:,0]>.65)&(local[:,2]>.65))]
    x=np.column_stack((existing,_train_context(ticks,units,grid[0],True,len(signal),refs)))
    nx=np.column_stack((novel,_train_context(t,u,grid[0],False,len(signal),refs)))
    return dict(x=x,nx=nx,t=t,u=u,raw=raw)
