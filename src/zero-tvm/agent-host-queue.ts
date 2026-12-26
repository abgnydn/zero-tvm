/**
 * Small pure queue/dedupe state for agent-host.
 *
 * Extracted so the real host and node tests use the same logic (no drift).
 * No DOM/fetch imports.
 */

export class HostJobQueue {
  constructor(maxRecent = 64) {
    this.maxRecent = maxRecent
    this.busy = false
    this.activeJobId = null
    this.localQueue = []
    this.recentDone = new Set()
  }

  /** True when job is already running, queued locally, or recently completed. */
  isDuplicate(id) {
    return this.activeJobId === id || this.localQueue.some((j) => j.id === id) || this.recentDone.has(id)
  }

  /**
   * Accept a job: returns 'drop' (duplicate), 'queued' (busy, queued locally),
   * or 'start' (caller should run it now).
   */
  accept(job) {
    if (this.isDuplicate(job.id)) return 'drop'
    if (this.busy) {
      this.localQueue.push(job)
      return 'queued'
    }
    this.busy = true
    this.activeJobId = job.id
    return 'start'
  }

  /**
   * Mark the active job finished. Records id in recentDone only when the
   * terminal emit was delivered (lost POST => allow genuine retry on re-dispatch).
   * Returns the next queued job to start, if any.
   */
  finish(id, terminalDelivered) {
    if (terminalDelivered) {
      this.recentDone.add(id)
      if (this.recentDone.size > this.maxRecent) this.recentDone.delete(this.recentDone.values().next().value)
    }
    this.busy = false
    this.activeJobId = null
    return this.localQueue.shift() ?? null
  }
}

/** Interpret a fetch Response (or thrown fetch error) as terminal delivery. */
export async function postTerminal(fetchFn, body) {
  try {
    const r = await fetchFn(body)
    return r.ok === true
  } catch {
    return false
  }
}
