"""Experimental VanillaSort refinement with cross-validated splits of mixed units."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
import spikeinterface as si
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine._legacy import recall_postprocessing as post
from vanillasort.engine._legacy.template_competition import measure, reassign
if __package__:
    from .polish import corrections
    from .split_wave import modes,apply_modes
else:
    from vanillasort.engine._legacy.polish import corrections
    from vanillasort.engine._legacy.split_wave import modes, apply_modes


@contextmanager
def _disk_residual(white,rec,seed,grid,folder,workers):
    with TemporaryDirectory(dir=folder) as temp:
        dest=Path(temp)/"residual.npy"
        core.parallel.voltage.catalog(white,rec,seed,model=grid,residual_path=dest,only_subtract=True)
        residual=np.load(dest,mmap_mode="r")
        try:yield residual
        finally:residual._mmap.close()


def grid_splits(white,rec,seed,folder,rule,workers=4,*,residual_source=None):
    if not len(seed.unit_ids):return seed,[],[]
    with ThreadPoolExecutor(workers) as pool:
        grid=core.parallel._voltage_grid(white,rec,seed,pool,workers)
    with (residual_source or _disk_residual)(white,rec,seed,grid,folder,workers) as residual:
        offers=modes(residual,white,grid,seed,search=rule=="validated")
    out,decisions=apply_modes(seed,offers,rule)
    active=[int(d["index"]) for d in decisions]+list(range(len(seed.unit_ids),len(out.unit_ids)))
    return out,active,decisions


def masked_trains(old,new,mask):
    out={u:(new if mask[i] else old).get_unit_spike_train(u) for i,u in enumerate(old.unit_ids)}
    result=si.NumpySorting.from_unit_dict(out,old.sampling_frequency)
    old.copy_metadata(result)
    return result


def families(white,rec,sorting,active,rounds,workers=4):
    local=core._refinement_settings(5.2)
    mask=np.zeros(len(sorting.unit_ids),bool)
    mask[active]=True
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(rounds):
            report={"voltage_block_workers":[]}
            grid=local._voltage_grid(white,rec,sorting,pool,workers)
            events=local._voltage_catalog(white,rec,sorting,grid,workers,pool,report)
            corrected,_=local.voltage.materialize(sorting,events,"calibrated",clean=True)
            sorting=masked_trains(sorting,corrected,mask)
            rows=measure(white,grid[1:],sorting,workers=workers)
            rows=rows[mask[rows[:,1].astype(int)]&mask[rows[:,2].astype(int)]]
            sorting,moves=reassign(sorting,rows,"small_margin")
            model=([sorting.get_unit_spike_train(u) for u in sorting.unit_ids],*grid[1:])
            extra=local._voltage_catalog(white,rec,sorting,model,workers,pool,report)
            allowed=mask[extra["u"]]
            selection={k:extra[k][allowed] for k in ("t","u","features")}
            sorting,n=post._add_supported(sorting,selection,local.mixed.fast.b.within_unit_keep)
            yield sorting,dict(reassigned=len(moves),added=n)


def _credible(d,median_count):
    return (d["near"]>=max(4,.48*d["chance"])
            and d["count"]>=max(60,.10*median_count)
            and d["coverage"]>=.68 and d["delta_repeat"]>=.73)


def _subset(base,split,decisions,accepted):
    if not decisions:return base
    # Each child owns exactly the indices removed from its parent.
    offers=[(d["index"],split.get_unit_spike_train(split.unit_ids[len(base.unit_ids)+j]),d)
            for j,d in enumerate(decisions) if accepted(d)]
    return apply_modes(base,offers,"moderate")[0]


def refine(white,recording,base,folder,*,workers=4):
    """Return one fixed adaptive prediction, its conservative variant and label-only controls."""
    split,_,decisions=grid_splits(white,recording,base,folder,"moderate",workers)
    count=len(base.to_spike_vector())
    counts=base.count_num_spikes_per_unit(outputs="array")
    median=float(np.median(counts)) if len(counts) else 0
    eligible=lambda d:_credible(d,median)
    solid=[d for d in decisions if eligible(d)]
    subset=_subset(base,split,decisions,eligible)
    mass=sum(d["count"] for d in solid)/max(1,count)
    crowded=len(solid)>=3 and mass>=.045
    audit=dict(initial_splits=decisions,credible_splits=len(solid),credible_spike_fraction=mass,
               crowded=crowded,global_rounds=0,family_rounds=0,mode="labels")
    if crowded:
        steps=corrections(white,recording,base,2,workers=workers)
        try:
            first,stats=next(steps)
            audit["first_reassigned_fraction"]=stats["reassigned"]/max(1,count)
            if audit["first_reassigned_fraction"]>=.012:
                polished,_=next(steps)
            else:polished=None
        finally:
            steps.close()
        if polished is not None:
            out,active,ds=grid_splits(white,recording,polished,folder,"moderate",workers)
            audit.update(mode="refine_and_split",global_rounds=2,first_splits=ds)
            if active:
                for out,_ in families(white,recording,out,active,2,workers=workers):pass
                audit["family_rounds"]=2
            out,_,second=grid_splits(white,recording,out,folder,"moderate",workers)
            audit["second_splits"]=second
            return out,out,subset,audit
    return subset,base,subset,audit


def sort_recording(recording,work_folder,*,conservative=False,**native_options):
    """Run VanillaSort once, then test for mixed waveforms on the same recorded interval."""
    folder=Path(work_folder)
    folder.mkdir(parents=True,exist_ok=True)
    base,audit,decisions,ledger,additions=core.sort_recording(recording,folder,**native_options)
    workers=core.parallel._worker_count(native_options.get("cpu_threads",core.DEFAULT_CPU_THREADS))
    with TemporaryDirectory(dir=folder) as temp,threadpool_limits(1):
        core.parallel.voltage.whiten_recording(recording,Path(temp))
        white=np.load(Path(temp)/"whitened.npy",mmap_mode="r")
        try:
            adaptive,protected,_,details=refine(white,recording,base,temp,workers=workers)
        finally:white._mmap.close()
    result=protected if conservative else adaptive
    for key in base.get_annotation_keys():
        result.annotate(**{key:base.get_annotation(key)})
    result.annotate(residual_waveform_splits=True)
    return result,{**audit,"waveform_splits":details},decisions,ledger,additions
