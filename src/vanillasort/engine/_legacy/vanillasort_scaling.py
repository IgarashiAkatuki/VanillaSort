"""Scaling study preset: strict FP32, geometry-derived cover patches, threshold .039.

Keep native clustering patches, local K10, DAE, verified merge,
template recovery and blind drift tracking. Neural detector NMS is 30 samples;
postclassification deduplication and recovery retain 12 samples at 30 kHz.
No ground truth, neuron count or true motion is accepted by this entry point.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse,copy,inspect,sys,types
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent.parent
from vanillasort.engine._legacy import vanillasort_detector as fast
b,v=fast.b,fast.v


def clone(fn,namespace,name=None):
    result=types.FunctionType(fn.__code__,namespace,name or fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__=copy.copy(fn.__kwdefaults__)
    return result


@contextmanager
def strict_fp32():
    old=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,
         torch.backends.cudnn.allow_tf32,torch.get_default_dtype())
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_default_dtype(torch.float32)
    try:
        with torch.autocast('cuda',enabled=False):yield
    finally:
        torch.set_default_dtype(old[3])
        torch.set_float32_matmul_precision(old[0])
        torch.backends.cuda.matmul.allow_tf32=old[1]
        torch.backends.cudnn.allow_tf32=old[2]


def sort_recording(recording,work_folder,*,device='cuda',model_path=b.MODEL_PATH):
    state={'gmm':[],'gate_calls':[],'detector_calls':[],'embedding_calls':0}
    locations,dense=b.local_neighborhoods(recording,mode='dense')
    chosen=fast.detector_neighborhoods(recording,dense,locations,'cover')
    assert recording.get_num_channels()>=4 and 0<len(chosen)<=len(dense)
    assert recording.get_num_segments()==1 and recording.get_sampling_frequency()==30000
    np.testing.assert_array_equal(np.sort(np.concatenate([o for _,o in chosen])),np.arange(recording.get_num_channels()))
    proxy=types.SimpleNamespace(**vars(b))
    def resolve(*args,**kwargs):
        config,info=b.resolve_model(*args,**kwargs)
        config=copy.deepcopy(config)
        config['refractory_samples']=30
        config['profiles']['d1']['base_threshold']=.039
        assert config['profiles']['d1']['direct_keep']==.045
        state['config']=config
        return config,info
    proxy.resolve_model=resolve
    def select(*args,**kwargs):
        positions,audit=b.select_candidates(*args,**kwargs)
        assert audit['threshold']==.039 and audit['direct_keep']==.045 and audit['mode']=='snr'
        state['gate_calls'].append(audit)
        return positions,audit
    proxy.select_candidates=select
    merge_module=fast.previous.merged
    merge_namespace=dict(merge_module.quality_merge.__globals__)
    def evidence(samples,scores,stats,cache,fs,refractory_samples=12,params=None):
        return merge_module.MergeEvidence(samples,scores,stats,cache,fs,30,params)
    merge_namespace['MergeEvidence']=evidence
    merge=clone(merge_module.quality_merge,merge_namespace)
    def quality_merge(samples,scores,stats,cache,fs,quality=None,unit_groups=None,refractory_samples=12,verification=None):
        labels,keep,audit=merge(samples,scores,stats,cache,fs,quality,unit_groups,12,verification)
        state['quality_merge']=audit
        state['cross_nms_pairs_checked']=0
        local_labels=stats['units'][stats['indices']]
        patch_ids=(local_labels//10).astype(int)
        for i,(channels,_) in enumerate(dense):
            for j in range(i,len(dense)):
                if not np.intersect1d(channels,dense[j][0]).size:continue
                take=(patch_ids==i)|(patch_ids==j)
                assert np.all(np.diff(np.sort(samples[take]))>30)
                state['cross_nms_pairs_checked']+=1
        return labels,keep,audit
    previous=types.SimpleNamespace(**vars(fast.previous))
    previous.merged=types.SimpleNamespace(**vars(merge_module))
    previous.merged.quality_merge=quality_merge
    assert previous.recovery.PARAMETERS['refractory_samples']==12
    def estimate(rec):
        print('START_BLIND_MOTION',flush=True)
        result=fast.previous.estimate_recording(rec)
        print('BLIND_MOTION_ACTIVE',[m['active'] for m in result],flush=True)
        return result
    previous.estimate_recording=estimate
    def refine(*args,**kwargs):
        print('START_DRIFT_TRACKING',flush=True)
        result=fast.previous.refine(*args,**kwargs)
        print('DRIFT_TRACKING_COMPLETE',flush=True)
        return result
    previous.refine=refine
    namespace=dict(vars(fast))
    namespace.update(b=proxy,previous=previous)
    for name,value in vars(fast).items():
        if inspect.isfunction(value) and value.__globals__ is vars(fast):
            namespace[name]=clone(value,namespace)
    detect=namespace['_detect']
    def monitored_detect(context,cache,coords,channels,owners,precision,prob_cache,return_primary=False):
        assert precision=='exact' and context.config['refractory_samples']==30
        assert not torch.is_autocast_enabled('cuda')
        assert all(p.dtype==torch.float32 for p in context.detector.fn.parameters())
        result=detect(context,cache,coords,channels,owners,precision,prob_cache,return_primary)
        assert np.all(np.diff(result[0])>30)
        state['detector_calls'].append(dict(channels=channels,owners=owners,owned_events=len(result[0])))
        print('DETECTOR',f"{len(state['detector_calls'])}/{len(chosen)}",'FP32 cover',flush=True)
        return result
    namespace['_detect']=monitored_detect
    def cluster(features,auxiliary,padded,ids,samples,scores,fs,params,config):
        result,audit=b.pipeline.cluster(features,auxiliary,padded,ids,samples,scores,fs,
            params['components'],params['seed'],config)
        assert params['components']==10
        state['gmm'].append(audit)
        print('GMM',f"{len(state['gmm'])}/{len(dense)}",'K10',flush=True)
        return result['labels']
    namespace['_cluster_job']=cluster
    embedding=namespace['_embedding_inputs']
    def monitor_embedding(*args,**kwargs):
        result=embedding(*args,**kwargs)
        state['embedding_calls']+=1
        return result
    namespace['_embedding_inputs']=monitor_embedding
    backend=namespace['_backend']
    def checked_backend(*args,**kwargs):
        result=backend(*args,**kwargs)
        seed_sort=result[0]
        for unit in seed_sort.unit_ids:
            assert np.all(np.diff(seed_sort.get_unit_spike_train(unit))>12)
        return result
    namespace['_backend']=checked_backend
    with strict_fp32():
        sorting,audit,events=namespace['sort_recording'](recording,work_folder,device=device,model_path=model_path,
            precision='fp32',workers=1,cache_memory_mb=256,detector_cache=None,
            detection_threshold=.039,components=10,detector_batch=8,detector_geometry='cover',detector_execution='serial')
        policy=dict(parameter_dtype='float32',autocast_enabled=torch.is_autocast_enabled('cuda'),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    assert len(state['detector_calls'])==len(chosen)
    assert len(state['gmm'])==state['embedding_calls']<=len(dense)
    assert audit['speed']['detector_neighborhoods']==len(chosen) and audit['speed']['clustering_neighborhoods']==len(dense)
    for unit in sorting.unit_ids:assert np.all(np.diff(sorting.get_unit_spike_train(unit))>12)
    audit.update(study_config=state['config'],study_gmm=state['gmm'],gate_calls=state['gate_calls'],
        detector_calls=state['detector_calls'],quality_merge=state['quality_merge'],fp32_policy=policy,
        nms_policy=dict(neural_detection_samples=30,cross_neighborhood_samples=30,
            merge_evidence_censored_samples=30,postclassification_samples=12,recovery_samples=12,evaluation_samples=12),
        cross_nms_pairs_checked=state['cross_nms_pairs_checked'],ground_truth_used=False,
        actual_gmm_fits=len(state['gmm']),empty_native_patches=len(dense)-len(state['gmm']))
    sorting.annotate(detector_threshold=.039,detector_nms_radius_ms=1.,strict_fp32=True,
        detector_neighborhood_count=len(chosen),clustering_neighborhood_count=len(dense),ground_truth_used=False)
    return sorting,audit,events


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    result,audit,events=sort_recording(v.si.load(args.recording),args.output/'work')
    result.save(folder=args.output/'sorting')
    b.write_json(args.output/'audit.json',audit)
    np.savez_compressed(args.output/'events.npz',**events)
