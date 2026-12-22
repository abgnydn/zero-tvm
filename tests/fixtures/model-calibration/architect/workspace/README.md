# shard-cache

`planLayers(start, end, total)` describes the layer indices owned by an
inference stage. `allocateStageCache(spec, range)` allocates per-layer cache
metadata and staging buffers for that stage.

Invariant: a stage that owns layers `[start, end)` must allocate cache state
only for layers inside its range. Memory for layers outside the range belongs
to other stages and must not be allocated here.
