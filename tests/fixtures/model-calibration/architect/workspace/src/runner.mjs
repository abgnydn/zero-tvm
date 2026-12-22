import { allocateStageCache } from './cache.mjs'

export function describeStage(spec, range) {
  const cache = allocateStageCache(spec, range)
  return {
    range: `${range.start}-${range.end}`,
    allocatedLayers: cache.meta.layers.length,
    totalBytes: cache.totalBytes,
  }
}
