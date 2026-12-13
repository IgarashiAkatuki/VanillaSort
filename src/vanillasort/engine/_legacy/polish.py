"""Iteratively update local templates after relabeling and recover residual events."""
from concurrent.futures import ThreadPoolExecutor
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine._legacy import recall_postprocessing as post
from vanillasort.engine._legacy.template_competition import measure, reassign


def corrections(signal, recording, initial, rounds, *, workers=4, z=5.2):
    local=core._refinement_settings(z)
    sorting=initial
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(rounds):
            report={"voltage_block_workers":[]}
            grid=local._voltage_grid(signal,recording,sorting,pool,workers)
            events=local._voltage_catalog(signal,recording,sorting,grid,workers,pool,report)
            sorting,changes=local.voltage.materialize(sorting,events,"calibrated",clean=True)
            evidence=measure(signal,grid[1:],sorting,workers=workers)
            sorting,moves=reassign(sorting,evidence,"small_margin")
            model=([sorting.get_unit_spike_train(u) for u in sorting.unit_ids],*grid[1:])
            residual=local._voltage_catalog(signal,recording,sorting,model,workers,pool,report)
            sorting,extra=post._add_supported(sorting,residual,local.mixed.fast.b.within_unit_keep)
            yield sorting,dict(changes=changes,reassigned=len(moves),added=extra)
