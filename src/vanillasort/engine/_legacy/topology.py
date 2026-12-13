"""Split mixed spike trains, then test nearby trains for duplicate fragments."""
from time import perf_counter
from threadpoolctl import threadpool_limits
from vanillasort.engine._legacy.voltage_post import V
from vanillasort.engine._legacy.refractory_split import find, apply
from vanillasort.engine._legacy.fragment_pairs import describe, join

def refine(white,rec,base,workers=4,*,spatial=False):
    with threadpool_limits(1):
        begin=perf_counter()
        offers,window=find(white,rec,base,workers,spatial=spatial)
        split,decisions=apply(base,offers,"balanced" if spatial else "strict")
        split_seconds=perf_counter()-begin
        begin=perf_counter()
        edges=describe(white,rec,split,workers)
        result,links=join(split,edges,"adaptive",len(white))
        join_seconds=perf_counter()-begin
    return result,dict(refractory_samples=window,splits=decisions,joins=links,
                       split_seconds=split_seconds,join_seconds=join_seconds)
