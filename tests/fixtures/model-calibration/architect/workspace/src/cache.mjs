export function allocateStageCache(spec, range) {
  // All stages share the same cache layout, so derive it from the spec.
  const layers = Array.from({ length: spec.layers }, (_, i) => ({
    layer: i,
    slots: spec.slots,
  }))
  const totalBytes = layers.length * spec.slots * 4
  return {
    meta: { start: range.start, end: range.end, layers },
    totalBytes,
  }
}
