"""Threshold-only comparison of VanillaSort v3; original sources stay intact.

No target global unit count, GT, or fixed-K postprocessor enters sort_recording.
Only the benchmark/development commands load GT, after sorting has finished.
Uses the previous standalone experiment solely for exact filtering/model helpers.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

from vanillasort.engine._legacy import multichannel_optimizations_20261204 as b
import numpy as np
import spikeinterface as si
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "vanillasort_threshold_0139_20261204"
DEFAULT_QUALITY = dict(min_events=20, min_peak=2.5, max_offset=8,
    min_anchor_coherence=0.5, min_coherent_events=100,
    duplicate_cosine=0.95, max_amplitude_ratio=1.5,
    min_fragment_coherence=0.5, fragment_cosine=0.9, min_margin=0.03,
    amplitude_weight=0.25)


def center_crop_channels(x, max_channels):
    """The released model's exact crop, with one batched device copy."""
    batch,length,channels=x.shape
    if channels<=max_channels:
        return x
    start=max(0,min(channels//2-max_channels//2,channels-max_channels))
    output=torch.empty((batch,length,max_channels),device=x.device,dtype=torch.get_default_dtype())
    output.copy_(x[:,:,start:start+max_channels])
    return output


class FixedBatchGraph:
    """FP32 CUDA graph for the original full batch; tails remain eager.

    Captured outputs alias static memory and must be consumed before replay.
    Both callers immediately copy their output to CPU before the next call.
    Capture/warmup costs are inside the measured sorting interval.
    """
    def __init__(self, fn, batch_size):
        self.fn,self.batch_size=fn,batch_size
        self.graph=None
        self.disabled=False
        self.captures=self.replays=self.eager_calls=0

    @torch.inference_mode()
    def __call__(self,*args):
        if self.disabled or args[0].device.type!="cuda" or len(args[0])!=self.batch_size:
            self.eager_calls+=1
            return self.fn(*args)
        if self.graph is None:
            try:
                self.inputs=tuple(a.clone() for a in args)
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.fn(*self.inputs)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output=self.fn(*self.inputs)
                self.captures+=1
            except torch.cuda.OutOfMemoryError:
                self.disabled=True
                self.graph=None
                self.inputs=()
                torch.cuda.empty_cache()
                self.eager_calls+=1
                return self.fn(*args)
        if any(a.shape!=s.shape or a.dtype!=s.dtype for a,s in zip(args,self.inputs)):
            self.eager_calls+=1
            return self.fn(*args)
        for value,target in zip(args,self.inputs):
            target.copy_(value)
        self.graph.replay()
        self.replays+=1
        return self.output

    def audit(self):
        return dict(captures=self.captures,replays=self.replays,eager_calls=self.eager_calls,oom_disabled=self.disabled)


class AcceleratedContext(b.InferenceContext):
    def __init__(self, config, device, params):
        super().__init__(config,device,params)
        self.detector=FixedBatchGraph(self.detector,self.detector_batch)
        max_channels=self.embedder.max_channels
        # Instance-local adaptation: no package/module monkeypatch and no weight changes.
        self.embedder.channel_truncation=lambda x:center_crop_channels(x,max_channels)
        embedder=self.embedder
        self.embedding_graph=FixedBatchGraph(lambda x:embedder.transform(x,None),self.embedding_batch)

    @torch.inference_mode()
    def embeddings(self, inputs):
        start,rows,retries=0,[],[]
        while start<len(inputs):
            count=min(self.embedding_batch,len(inputs)-start)
            x=values=None
            try:
                x=inputs[start:start+count].to(self.device)
                values=self.embedding_graph(x)
                if values.shape!=(count,32) or not torch.isfinite(values).all():
                    raise ValueError("Invalid accelerated HuiduRep output")
                rows.append(values.cpu().numpy())
            except torch.cuda.OutOfMemoryError:
                retries.append(dict(start=start,batch_size=self.embedding_batch))
                del x,values
                torch.cuda.empty_cache()
                if count<=1:
                    raise RuntimeError("One embedding does not fit on the selected device") from None
                self.embedding_batch=max(1,count//2)
                continue
            start+=count
        raw=np.concatenate(rows)
        scaler=b.pipeline.StandardScaler().fit(raw)
        features=scaler.transform(raw).astype(np.float32)
        return features,dict(final_batch_size=self.embedding_batch,successful_batches=len(rows),oom_retries=retries,
            graph=self.embedding_graph.audit(),feature_sha256=b.hashlib.sha256(features.tobytes()).hexdigest(),
            mean=scaler.mean_,scale=scaler.scale_)


def cluster_patch(context, cache, channels, samples, scores):
    if not isinstance(context,AcceleratedContext) or not len(samples):
        return b.cluster_patch(context,cache,channels,samples,scores)
    if len(samples)<context.params["components"]:
        raise ValueError("Fewer events than the fixed local GMM component count")
    kind="detector" if context.params["profile"]=="canonical" else "physical"
    waves=cache.windows(samples,30,30,channels,kind=kind)
    amplitudes=np.ptp(waves,axis=1)
    auxiliary,_=b.ops.amplitude_contrasts(amplitudes.astype(np.float64))
    ids=np.flatnonzero((samples>=32)&(samples+32<=cache.frames))
    padded=cache.windows(samples[ids],32,32,channels,kind=kind)
    inputs=b.ops.preprocess_spikeforest_data(waves,normalize=True,interpolate=90,repeat=True,repeat_times=3,max_channels=11)
    del waves
    features,embedding_audit=context.embeddings(inputs)
    del inputs
    result,audit=b.pipeline.cluster(features,auxiliary,padded,ids,samples,scores,cache.fs,
        context.params["components"],context.params["seed"],context.config)
    main_channels={int(u):int(channels[np.argmax(np.median(amplitudes[result["labels"]==u],axis=0))]) for u in np.unique(result["labels"])}
    return result["labels"],dict(events=len(samples),embedding=embedding_audit,clustering=audit,main_channel_indices=main_channels)


def dataset_path(case):
    if case == "dev":
        return ROOT / "dataset_ch8_s60_seed0"
    if case.startswith("32") or int(case[2:]) <= 3:
        return ROOT / "gmm_benchmark" / case / "dataset"
    return ROOT / "fixed_k_merge" / case / "dataset"


class WaveCache:
    """Read-only adapter for historical 72-sample development wave caches."""
    def __init__(self, path, samples):
        self.waves = np.load(path, mmap_mode="r")
        self.samples = samples

    def windows(self, samples, before, after, scaled=False):
        assert before == after == 36 and scaled
        ids = np.searchsorted(self.samples, samples)
        np.testing.assert_array_equal(self.samples[ids], samples)
        return np.array(self.waves[ids], copy=True)


class LocalQualityTemplates(b.StreamingTemplates):
    """Use a neuron's four strongest channels for its event-quality statistic.

    Full-channel templates are retained for matching and localization. Unrelated
    spikes on remote channels therefore cannot veto a clean local spike. The
    support is selected from the median template, not separately per event.
    """
    def summarize(self, ids):
        ids=np.asarray(ids,np.int64)
        ids=ids[np.argsort(self.samples[ids],kind="stable")]
        unique_ids=ids[b.within_unit_keep(self.samples[ids],self.scores[ids],np.zeros(len(ids),int),2)]
        selected=unique_ids
        cap=self.params["template_sample_cap"]
        if len(selected)>cap:
            selected=selected[np.linspace(0,len(selected)-1,cap).astype(int)]
        waves=self.cache.windows(self.samples[selected],36,36,scaled=True)
        waves-=waves.mean(axis=1,keepdims=True)
        self.peak_waveform_bytes=max(self.peak_waveform_bytes,waves.nbytes)
        self.extractions+=1
        median_fn = getattr(self.cache, "template_median", None)
        median = np.median(waves, axis=0) if median_fn is None else median_fn(waves)
        center=int(np.clip(30+np.argmax(np.max(np.abs(median[30:43]),axis=1))-36,-4,4))
        template=median[6+center:66+center].copy()
        template-=template.mean(axis=0,keepdims=True)
        values=waves[:,6+center:66+center].copy()
        values-=values.mean(axis=1,keepdims=True)
        spatial=np.square(template).sum(axis=0)
        channels=np.argsort(-spatial,kind="stable")[:min(4,len(spatial))]

        def coherent_fraction(v,t):
            v=v.reshape(len(v),-1)
            t=t.ravel()
            norm2=float(t@t)
            dot=v@t
            energy=np.sum(v*v,axis=1)
            signal=np.maximum(energy-v.shape[1],0.25*norm2)
            cosine=dot/np.maximum(np.sqrt(signal*norm2),1e-8)
            amplitude=dot/max(norm2,1e-8)
            return float(((cosine>=0.9)&(amplitude>=2/3)&(amplitude<=1.5)).mean())

        coherence_full=coherent_fraction(values,template)
        coherence=coherent_fraction(values[:,:,channels],template[:,channels])
        return dict(ids=ids,unique_ids=unique_ids,template=template,norm=float(np.linalg.norm(template)),
            count=len(unique_ids),coherence=coherence,coherence_full=coherence_full,quality_channels=channels,
            peak=float(np.abs(median).max()),offset=int(np.unravel_index(np.abs(median).argmax(),median.shape)[0])-36,
            main_channel=int(np.argmax(spatial)))


def summarize_clusters(cache, samples, scores, labels, locations):
    store = LocalQualityTemplates(cache, samples, scores, locations, b.PARAMETERS)
    units, indices = np.unique(labels, return_inverse=True)
    if not len(units):
        return dict(units=units, indices=indices, templates=np.empty((0,60,len(locations)),np.float32),
            counts=np.empty(0,int), coherence=np.empty(0), peaks=np.empty(0), offsets=np.empty(0,int),
            main_channels=np.empty(0,int), norms=np.empty(0), similarity=np.empty((0,0)), logratio=np.empty((0,0)),
            coherence_full=np.empty(0),quality_channels=np.empty((0,min(4,len(locations))),int),peak_waveform_bytes=0)
    stats = [store.summarize(np.flatnonzero(indices == i)) for i in range(len(units))]
    templates = np.asarray([s["template"] for s in stats])
    similarity = np.eye(len(units), dtype=np.float32)
    for shift in range(-3,4):
        left = templates[:, max(0,shift):min(60,60+shift)].reshape(len(units),-1)
        right = templates[:, max(0,-shift):min(60,60-shift)].reshape(len(units),-1)
        values = left @ right.T / np.maximum(np.linalg.norm(left,axis=1)[:,None] * np.linalg.norm(right,axis=1)[None,:],1e-12)
        similarity = np.maximum(similarity,values)
    norms = np.linalg.norm(templates.reshape(len(units),-1),axis=1)
    lognorm = np.log(np.maximum(norms,1e-8))
    return dict(units=units, indices=indices, templates=templates,
        counts=np.asarray([s["count"] for s in stats]), coherence=np.asarray([s["coherence"] for s in stats]),
        coherence_full=np.asarray([s["coherence_full"] for s in stats]),
        quality_channels=np.asarray([s["quality_channels"] for s in stats]),
        peaks=np.asarray([s["peak"] for s in stats]), offsets=np.asarray([s["offset"] for s in stats]),
        main_channels=np.asarray([s["main_channel"] for s in stats]), norms=norms,
        similarity=similarity, logratio=lognorm[:,None]-lognorm[None,:],
        peak_waveform_bytes=store.peak_waveform_bytes)


def quality_merge(samples, scores, stats, quality=None, unit_groups=None, refractory_samples=12):
    """Choose any number of good anchors, absorb compatible fragments, reject noise.

    Anchors remain fixed to avoid a chain of weak pairwise similarities joining
    distinct neurons. No fallback fills a requested number of output units.
    Same probe/shank/group partition is required for every cross-cluster match.
    """
    q = {**DEFAULT_QUALITY, **(quality or {})}
    units, indices = stats["units"], stats["indices"]
    counts, coherence = stats["counts"], stats["coherence"]
    core = (counts>=q["min_events"]) & (stats["peaks"]>=q["min_peak"]) & (np.abs(stats["offsets"])<=q["max_offset"])
    eligible = core & (coherence>=q["min_anchor_coherence"]) & (counts*coherence>=q["min_coherent_events"])
    sim, ratio = stats["similarity"], stats["logratio"]
    compatible = np.ones(sim.shape,bool) if unit_groups is None else np.asarray([
        [unit_groups[int(u)] == unit_groups[int(v)] for v in units] for u in units],bool)
    rank = np.argsort(-counts*coherence,kind="stable")
    anchors = []
    for i in rank[eligible[rank]]:
        if anchors and np.any(compatible[i,anchors] & (sim[i,anchors]>=q["duplicate_cosine"]) &
                              (np.abs(ratio[i,anchors])<=np.log(q["max_amplitude_ratio"]))):
            continue
        anchors.append(int(i))
    anchors = np.asarray(anchors,int)
    mapping = np.full(len(units),-1,np.int32)
    chosen_cosine = np.zeros(len(units))
    margins = np.zeros(len(units))
    accepted = np.zeros(len(units),bool)
    if len(anchors):
        distance = 1-sim[:,anchors]+q["amplitude_weight"]*np.abs(ratio[:,anchors])
        distance[~compatible[:,anchors]] = np.inf
        order = np.argsort(distance,axis=1,kind="stable")
        best, rows = order[:,0], np.arange(len(units))
        chosen_cosine = sim[rows,anchors[best]]
        margins = distance[rows,order[:,1]]-distance[rows,best] if len(anchors)>1 else np.full(len(units),np.inf)
        accepted = core & (coherence>=q["min_fragment_coherence"]) & compatible[rows,anchors[best]] & (
            chosen_cosine>=q["fragment_cosine"]) & (np.abs(ratio[rows,anchors[best]])<=np.log(q["max_amplitude_ratio"])) & (margins>=q["min_margin"])
        mapping[accepted] = best[accepted]
        mapping[anchors] = np.arange(len(anchors))
        accepted[anchors] = True
    labels = mapping[indices]
    priority = scores + np.isin(indices,anchors).astype(np.float32)
    keep = np.zeros(len(samples),bool)
    ids = np.flatnonzero(labels>=0)
    keep[ids] = b.within_unit_keep(samples[ids],priority[ids],labels[ids],refractory_samples)
    return labels,keep,dict(config=q, local_units=units, local_counts=counts,
        coherent_event_fraction=coherence, peaks=stats["peaks"], offsets=stats["offsets"],
        anchor_local_units=units[anchors], accepted_local_units=units[accepted], cluster_to_unit=mapping,
        main_channels=stats["main_channels"][anchors], output_units=len(anchors),
        rejected_events=int((labels<0).sum()), dedup_removed=int((labels>=0).sum()-keep.sum()),
        output_events=int(keep.sum()), ground_truth_used=False, target_unit_count=None,
        peak_template_waveform_bytes=stats["peak_waveform_bytes"])


def sorting_from_events(samples, labels, keep, fs):
    order = np.flatnonzero(keep)[np.argsort(samples[keep],kind="stable")]
    return si.NumpySorting.from_samples_and_labels(samples[order],labels[order].astype(np.int64),fs)


def sort_recording(recording, work_folder, *, params=None, quality=None, device="cuda", model_path=b.MODEL_PATH):
    p = {**b.PARAMETERS, "components":10, "neighborhood_mode":"dense", "accelerate":True,
         "detection_threshold":0.139, **(params or {})}
    threshold=float(p["detection_threshold"])
    if not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError("detection_threshold must be finite and in [0,1]")
    if recording.get_num_segments()!=1:
        raise ValueError("This experimental entry point currently supports one recording segment")
    if not np.isclose(recording.get_sampling_frequency(),30000,rtol=0,atol=1):
        raise ValueError("The detector requires 30 kHz")
    work_folder=Path(work_folder)
    config, model_info = b.resolve_model(model_path=model_path)
    # Override only this run's base score threshold. Checkpoint/config files,
    # direct_keep=0.045, SNR settings and every quality parameter stay unchanged.
    config=copy.deepcopy(config)
    config["profiles"][p["profile"]]["base_threshold"]=threshold
    locations, patches = b.local_neighborhoods(recording, mode=p["neighborhood_mode"])
    partitions = b.patch_partition_keys(recording,patches)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(p["cpu_threads"])
    audit = dict(parameters=p, model=model_info, config=config, neighborhoods=[dict(channels=c,owners=o) for c,o in patches], patches=[])
    cuda_devices=[] if torch.device(device).type!="cuda" else [torch.device(device).index or 0]
    try:
        with torch.random.fork_rng(devices=cuda_devices), threadpool_limits(limits=p["cpu_threads"]):
            torch.manual_seed(p["seed"])
            stage=time.perf_counter()
            context=(AcceleratedContext if p["accelerate"] else b.InferenceContext)(config,device,p)
            audit["model_load_seconds"]=time.perf_counter()-stage
            cache=b.PreprocessingCache(recording,0,config,p["profile"],work_folder/"cache_segment0",p["cache_memory_mb"])
            audit["preprocessing_seconds"]=cache.seconds
            try:
                pieces=[]
                unit_groups={}
                detection_seconds=clustering_seconds=0.0
                for patch,(channels,owners) in enumerate(patches):
                    stage=time.perf_counter()
                    events,da=b.detect_patch(context,cache,locations[channels],channels,owners,patch,0)
                    owned=events["owned"]
                    samples,scores=events["samples"][owned],events["scores"][owned]
                    detection_seconds+=time.perf_counter()-stage
                    stage=time.perf_counter()
                    # Preserve local clustering and the original ownership rule.
                    local,ca=cluster_patch(context,cache,channels,samples,scores)
                    clustering_seconds+=time.perf_counter()-stage
                    labels=local.astype(np.int64)+patch*p["components"]
                    unit_groups.update({int(u):partitions[patch] for u in np.unique(labels)})
                    pieces.append(dict(samples=samples,scores=scores,labels=labels,patches=np.full(len(samples),patch,np.int32)))
                    audit["patches"].append(dict(detection=da,clustering=ca))
                    print(f"PATCH {patch+1}/{len(patches)} owned={len(samples)} K={p['components']}",flush=True)
                events={k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
                audit.update(detection_seconds=detection_seconds,embedding_clustering_seconds=clustering_seconds,
                    owned_events_before_nms=len(events["samples"]))
                stage=time.perf_counter()
                valid=b.deduplicate_events(events["samples"],events["scores"],events["patches"],patches,config["refractory_samples"])
                order=np.flatnonzero(valid)[np.argsort(events["samples"][valid],kind="stable")]
                events={k:v[order] for k,v in events.items()}
                audit["cross_patch_nms_seconds"]=time.perf_counter()-stage
                stage=time.perf_counter()
                stats=summarize_clusters(cache,events["samples"],events["scores"],events["labels"],locations)
                labels,keep,qa=quality_merge(events["samples"],events["scores"],stats,quality,unit_groups,config["refractory_samples"])
                audit["quality_merge_seconds"]=time.perf_counter()-stage
                audit["quality_merge"]=qa
                if isinstance(context,AcceleratedContext):
                    audit["detector_graph"]=context.detector.audit()
                    audit["embedding_graph"]=context.embedding_graph.audit()
                audit["peak_window_bytes"]=cache.peak_window_bytes
                events["local_labels"]=events.pop("labels")
                events.update(labels=labels,keep=keep)
            finally:
                cache.close()
            sorting=sorting_from_events(events["samples"],events["labels"],events["keep"],recording.get_sampling_frequency())
            sorting.set_property("main_channel_id",np.asarray(recording.channel_ids)[qa["main_channels"]])
            sorting.annotate(ground_truth_used=False, experimental_quality_speed_v3=True,
                fixed_local_components=p["components"], detector_threshold=threshold)
            return sorting,audit,events,stats
    finally:
        torch.set_num_threads(old_threads)


def develop(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    # All choices and cases are recorded before evaluating them.
    configs=[]
    for coherence in (0.5,0.7,0.85):
        for duplicate in (0.9,0.95,0.98):
            for clean_count in (20,100):
                configs.append({**DEFAULT_QUALITY,"min_anchor_coherence":coherence,
                    "duplicate_cosine":duplicate,"min_coherent_events":clean_count})
    b.write_json(output/"plan.json",dict(cases=args.cases,configs=configs,gt_role="development scoring only; not an algorithm input"))
    rows=[]
    torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        for case in args.cases:
            folder=ROOT/"fixed_k_merge"/case
            events=dict(np.load(folder/"events.npz"))
            metadata=json.loads((folder/"cache.json").read_text(encoding="utf-8"))
            cache=WaveCache(folder/"waves.npy",events["samples"])
            stats=summarize_clusters(cache,events["samples"],events["scores"],events["labels"],np.asarray(metadata["locations"]))
            np.savez_compressed(output/f"{case}_statistics.npz",**stats)
            gt=si.load(dataset_path(case)/"ground_truth")
            for i,config in enumerate(configs):
                labels,keep,audit=quality_merge(events["samples"],events["scores"],stats,config)
                sorting=sorting_from_events(events["samples"],labels,keep,gt.get_sampling_frequency())
                metrics,_=b.evaluate(gt,sorting)
                rows.append(dict(case=case,config_id=i,quality=config,accuracy=metrics))
            best=max([r for r in rows if r["case"]==case],key=lambda r:r["accuracy"]["f1"])
            print(f"DEV {case} best={best['config_id']} F1={best['accuracy']['f1']:.6f} units={best['accuracy']['units']}",flush=True)
    means=[dict(config_id=i,mean_f1=float(np.mean([r["accuracy"]["f1"] for r in rows if r["config_id"]==i])),quality=c) for i,c in enumerate(configs)]
    # Exact F1 ties prefer the lower absolute event cutoff, retaining sensitivity
    # to low-rate cells instead of imposing a 100-spike requirement.
    means.sort(key=lambda r:(-r["mean_f1"],r["quality"]["min_coherent_events"]))
    b.write_json(output/"development.json",dict(rows=rows,ranked=means))
    b.write_json(output/"selected_quality.json",means[0]["quality"])
    print("SELECTED "+json.dumps(b.jsonable(means[:5])),flush=True)


def worker(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    recording=si.load(dataset_path(args.case)/"recording")
    if args.seconds:
        recording=recording.frame_slice(0,int(args.seconds*recording.get_sampling_frequency()))
    quality=json.loads(Path(args.quality).read_text(encoding="utf-8")) if args.quality else dict(DEFAULT_QUALITY)
    params=dict(components=args.components,neighborhood_mode=args.mode,accelerate=not args.eager,
        detection_threshold=args.threshold)
    before=b.source_manifest()
    b.warmup(recording,b.MODEL_PATH,args.device)
    b.synchronize(args.device)
    cuda=torch.device(args.device).type=="cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with b.MemoryMonitor() as monitor:
        start=time.perf_counter()
        sorting,audit,events,stats=sort_recording(recording,output,params=params,quality=quality,device=args.device)
        b.synchronize(args.device)
        elapsed=time.perf_counter()-start
    measurements=dict(seconds=elapsed,peak_rss_bytes=monitor.peak,initial_rss_bytes=monitor.initial,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0)
    sorting.save(folder=output/"sorting")
    assert b.sorting_digest(sorting)==b.sorting_digest(si.load(output/"sorting"))
    np.savez_compressed(output/"events.npz",**events)
    np.savez_compressed(output/"statistics.npz",**stats)
    gt=si.load(dataset_path(args.case)/"ground_truth")
    if args.seconds:
        gt=gt.frame_slice(0,int(args.seconds*recording.get_sampling_frequency()))
    metrics,agreement=b.evaluate(gt,sorting)
    np.save(output/"agreement.npy",agreement)
    after=b.source_manifest()
    assert before==after
    result=dict(case=args.case,mode=args.mode,parameters=params,quality=quality,
        duration_seconds=recording.get_total_duration(),measurements=measurements,accuracy=metrics,audit=audit,
        script_sha256=b.digest_file(__file__),source_unchanged=True,source_sha256=after,
        helper_sha256=b.digest_file(b.__file__),output_digest=b.sorting_digest(sorting),export_roundtrip_equal=True,
        environment=dict(python=sys.version,versions={p:b.importlib.metadata.version(p) for p in
            ("torch","numpy","scipy","scikit-learn","spikeinterface")},
            gpu=torch.cuda.get_device_name(0) if cuda else None),
        timing_scope="Full sorting after explicit CUDA warmup; model loading, preprocessing/cache IO, detection, features, GMM and quality merging included; export and evaluation excluded")
    b.write_json(output/"result.json",result)
    print(f"RESULT {args.case} {args.mode} K={args.components} threshold={args.threshold}: F1={metrics['f1']:.6f} P={metrics['precision']:.6f} R={metrics['recall']:.6f} units={metrics['units']} seconds={elapsed:.3f}",flush=True)


def benchmark(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    cases=["32s1","32s2"]
    before=b.source_manifest()
    data_before=b.dataset_manifest(cases)
    base_v3=ROOT/"vanillasort_quality_speed_v3.py"
    plan=dict(cases=cases,thresholds=[0.039,0.139],quality=DEFAULT_QUALITY,local_components=10,
        global_target_units=None,quality_channels=4,fp32_cuda_graphs=True,neighborhood_mode="dense",
        direct_keep=0.045,snr_gate=True,source_sha256=before,datasets=data_before,
        script_sha256=b.digest_file(__file__),helper_sha256=b.digest_file(b.__file__),
        base_v3_script_sha256=b.digest_file(base_v3),
        note="Only the detector base score threshold changes. At 0.139 all passing events bypass the unchanged 0.045 SNR gate trigger. Full GMM and postprocessing are recomputed. Paired runs are sequential, with reversed order in case 2; no exclusive-GPU timing claim.")
    b.write_json(output/"frozen_plan.json",plan)
    rows=[]
    for ci,case in enumerate(cases):
        thresholds=[0.039,0.139] if ci==0 else [0.139,0.039]
        for threshold in thresholds:
            name=f"threshold_{threshold:.3f}"
            folder=output/case/name
            folder.parent.mkdir(exist_ok=True)
            command=[sys.executable,"-B",str(Path(__file__)),"worker","--case",case,
                "--mode","dense","--components","10","--threshold",str(threshold),"--output",str(folder)]
            print(f"BEGIN {case} {name}",flush=True)
            with (folder.parent/f"{name}.log").open("w",encoding="utf-8") as log:
                result=b.subprocess.run(command,stdout=log,stderr=b.subprocess.STDOUT,
                    creationflags=getattr(b.subprocess,"CREATE_NO_WINDOW",0))
            if result.returncode:
                raise RuntimeError(f"Worker failed ({result.returncode}): {folder.parent / (name+'.log')}")
            r=json.loads((folder/"result.json").read_text(encoding="utf-8"))
            row=dict(case=case,threshold=threshold,accuracy=r["accuracy"],measurements=r["measurements"],
                output_digest=r["output_digest"],result_path=str(folder/"result.json"),
                stage_seconds={k:v for k,v in r["audit"].items() if k.endswith("_seconds")},
                neighborhoods=len(r["audit"]["neighborhoods"]),
                all_gmm_converged=all(p["clustering"].get("clustering",{}).get("converged",True) for p in r["audit"]["patches"]),
                template_waveform_peak_bytes=r["audit"]["quality_merge"]["peak_template_waveform_bytes"])
            assert all(p["detection"]["gate"]["threshold"]==threshold for p in r["audit"]["patches"])
            assert r["quality"]==DEFAULT_QUALITY
            if threshold==0.039:
                reference=json.loads((ROOT/"vanillasort_quality_speed_v3_20261204/benchmark_32ch"/case/"dense/result.json").read_text(encoding="utf-8"))
                row["matches_frozen_v3_sorting"]=r["output_digest"]==reference["output_digest"]
                assert row["matches_frozen_v3_sorting"]
            else:
                assert all(p["detection"]["gate"]["rejected_events"]==0 for p in r["audit"]["patches"])
            rows.append(row)
            b.write_json(output/"results_so_far.json",rows)
            print(f"DONE {case} {name}: F1={r['accuracy']['f1']:.6f}, units={r['accuracy']['units']}, seconds={r['measurements']['seconds']:.3f}",flush=True)
    after=b.source_manifest()
    data_after=b.dataset_manifest(cases)
    assert before==after and data_before==data_after
    assert b.digest_file(base_v3)==plan["base_v3_script_sha256"]
    b.write_json(output/"summary.json",dict(results=rows,source_unchanged=True,datasets_unchanged=True,plan=plan))
    print("BENCHMARK COMPLETE; original source and datasets unchanged",flush=True)


def selfcheck(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8)
    p={**b.PARAMETERS,"components":10}
    config,_=b.resolve_model(model_path=b.MODEL_PATH)
    reference=b.InferenceContext(config,"cuda",p)
    accelerated=AcceleratedContext(config,"cuda",p)
    crop_checks=[]
    with torch.inference_mode():
        for channels in (1,11,12,32,64):
            for dtype in (torch.float32,torch.float64):
                x=torch.randn(4,7,channels,device="cuda",dtype=dtype)
                a=reference.embedder.channel_truncation(x)
                c=center_crop_channels(x,reference.embedder.max_channels)
                assert a.dtype==c.dtype and a.stride()==c.stride() and torch.equal(a,c)
                crop_checks.append(dict(channels=channels,dtype=str(dtype),exact=True))
    recording=si.load(dataset_path("8s1")/"recording").frame_slice(0,300137)
    locations,patches=b.local_neighborhoods(recording)
    channels,owners=patches[0]
    cache=b.PreprocessingCache(recording,0,config,"d1",output/"cache",256)
    try:
        signal=cache.read("detector",channels)
        coords=locations[channels]-locations[channels].mean(axis=0,keepdims=True)
        times,scores,_=b.pipeline.infer_candidates(reference.detector,signal,coords,config,torch.device("cuda"),8)
        fast_times,fast_scores,_=b.pipeline.infer_candidates(accelerated.detector,signal,coords,config,torch.device("cuda"),8)
        np.testing.assert_array_equal(times,fast_times)
        np.testing.assert_array_equal(scores,fast_scores)
        selected=np.flatnonzero((times>=32)&(times+32<cache.frames))[:501]
        samples,weights=times[selected],scores[selected]
        waves=cache.windows(samples,30,30,channels)
        inputs=b.ops.preprocess_spikeforest_data(waves,normalize=True,interpolate=90,repeat=True,repeat_times=3,max_channels=11)
        features,_=b.pipeline.embeddings(reference.embedder,inputs,torch.device("cuda"),128)
        fast_features,_=accelerated.embeddings(inputs)
        np.testing.assert_array_equal(features,fast_features)
        with threadpool_limits(limits=8):
            labels,_=b.cluster_patch(reference,cache,channels,samples,weights)
            fast_labels,_=cluster_patch(accelerated,cache,channels,samples,weights)
        np.testing.assert_array_equal(labels,fast_labels)
    finally:
        cache.close()
    report=dict(cropping=crop_checks,detector_samples_exact=True,detector_scores_exact=True,
        detector_tail_samples=len(signal)%config["chunk_len"],features_exact=True,
        feature_rows=len(features),feature_max_abs=float(np.max(np.abs(features-fast_features))),
        residual_gmm_labels_exact=True,detector_graph=accelerated.detector.audit(),
        embedding_graph=accelerated.embedding_graph.audit())
    b.write_json(output/"selfcheck.json",report)
    print("SELFCHECK exact detector times/scores, features, local GMM/residual labels; full batches and tails verified",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    dev=sub.add_parser("develop")
    dev.add_argument("--cases",nargs="+",default=["dev","8s1","8s2","8s3"])
    dev.add_argument("--output",required=True)
    run=sub.add_parser("worker")
    run.add_argument("--case",required=True)
    run.add_argument("--output",required=True)
    run.add_argument("--mode",choices=["dense","cover"],default="dense")
    run.add_argument("--components",type=int,default=10)
    run.add_argument("--threshold",type=float,default=0.139,help="Detector base score threshold only; direct_keep stays 0.045")
    run.add_argument("--quality")
    run.add_argument("--seconds",type=float)
    run.add_argument("--device",default="cuda")
    run.add_argument("--eager",action="store_true",help="Disable CUDA graphs and vectorized cropping for an equivalence check")
    bench=sub.add_parser("benchmark")
    bench.add_argument("--output",required=True)
    check=sub.add_parser("selfcheck")
    check.add_argument("--output",required=True)
    args=parser.parse_args()
    {"develop":develop,"worker":worker,"benchmark":benchmark,"selfcheck":selfcheck}[args.command](args)


if __name__=="__main__":
    main()
