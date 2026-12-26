/**
 * Small pure queue/dedupe state for agent-host.
 *
 * Extracted so the real host and node tests use the same logic (no drift).
 * No DOM/fetch imports.
 */

export interface QueuedJob { id: string }

export class HostJobQueue<T extends QueuedJob = QueuedJob> {
  busy = false
  activeJobId: string | null = null
  readonly localQueue: T[] = []
  readonly recentDone = new Set<string>()
  readonly maxRecent: number

  constructor(maxRecent = 64) {
    this.maxRecent = maxRecent
  }

  /** True when job is already running, queued locally, or recently completed. */
  isDuplicate(id: string): boolean {
    return this.activeJobId === id || this.localQueue.some((j) => j.id === id) || this.recentDone.has(id)
  }

  /**
   * Accept a job: returns 'drop' (duplicate), 'queued' (busy, queued locally),
   * or 'start' (caller should run it now).
   */
  accept(job: T): 'drop' | 'queued' | 'start' {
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
  finish(id: string, terminalDelivered: boolean): T | null {
    if (terminalDelivered) {
      this.recentDone.add(id)
      if (this.recentDone.size > this.maxRecent) this.recentDone.delete(this.recentDone.values().next().value as string)
    }
    this.busy = false
    this.activeJobId = null
    return this.localQueue.shift() ?? null
  }
}

/** Interpret a fetch Response (or thrown fetch error) as terminal delivery. */
export async function postTerminal(
  fetchFn: (body: unknown) => Promise<{ ok: boolean }>,
  body: unknown,
  onError?: (err: unknown) => void,
): Promise<boolean> {
  try {
    const r = await fetchFn(body)
    return r.ok === true
  } catch (e) {
    onError?.(e)
    return false
  }
}
