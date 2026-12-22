export function median(values) {
  if (values.length === 0) {
    throw new Error('median of an empty array is undefined')
  }
  const sorted = values.sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) / 2
  }
  return sorted[mid]
}
