export async function runBatch(items, worker, limit) {
  const results = []
  const queue = items.map((item, index) => ({ item, index }))

  async function next() {
    const entry = queue.shift()
    if (!entry) return
    results.push(await worker(entry.item))
    await next()
  }

  const workers = Array.from(
    { length: Math.min(limit, items.length) },
    () => next(),
  )
  await Promise.all(workers)
  return results
}
