export function planLayers(start, end, total) {
  if (!Number.isInteger(start) || !Number.isInteger(end)) {
    throw new TypeError('start and end must be integers')
  }
  if (start < 0 || end > total || start >= end) {
    throw new RangeError('invalid stage range')
  }
  return Array.from({ length: end - start }, (_, i) => start + i)
}
