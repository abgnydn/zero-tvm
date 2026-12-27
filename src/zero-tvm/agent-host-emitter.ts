type EmitMessage = { type: 'delta' | 'done' | 'error' }
type Send = (serialized: string, signal?: AbortSignal) => Promise<{ ok: boolean; status: number }>

/** Batched so a 60-token/s stream is ~15 POSTs/s rather than 60. */
export class Emitter {
  private buf = ''
  private timer: ReturnType<typeof setTimeout> | null = null
  /** Serial tail of every send: later sends wait for earlier ones. */
  private tail: Promise<void> = Promise.resolve()
  /** Deltas ATTEMPTED for this job (sent or failed — the attempt is what counts). */
  private deltaCount = 0
  private readonly id: string
  private readonly send: Send
  private readonly log: (message: string) => void

  constructor(id: string, send: Send, log: (message: string) => void) {
    this.id = id
    this.send = send
    this.log = log
  }

  push(text: string): void {
    this.buf += text
    if (this.timer === null) {
      this.timer = setTimeout(() => { this.timer = null; void this.flush() }, 60)
    }
  }

  async flush(): Promise<void> {
    if (this.timer !== null) { clearTimeout(this.timer); this.timer = null }
    if (!this.buf) {
      // run() calls flush() and then posts the terminal. With nothing left to
      // buffer we must still wait for sends already queued: returning here is
      // what let done overtake a held delta and end the stream without it.
      await this.tail
      return
    }
    const text = this.buf
    this.buf = ''
    await this.post({ type: 'delta', text })
  }

  post<T extends EmitMessage>(message: T): Promise<boolean> {
    const terminal = message.type !== 'delta'
    if (message.type === 'delta') this.deltaCount++
    // The done terminal carries how many deltas this job ATTEMPTED (counted
    // at call time, before the tail runs them). The server compares that with
    // what actually arrived and fails a stream explicitly on a mismatch — a
    // lost ACK still counts as delivered, a never-sent delta does not. The
    // serial tail below guarantees every attempt settled before this terminal
    // is built, so the count is exact. No delta retries.
    const body = JSON.stringify({
      ...message,
      id: this.id,
      ...(message.type === 'done' ? { hostDeltas: this.deltaCount } : {}),
    })
    // Every send rides one serial tail in call order, so a terminal can never
    // reach the server before an earlier delta. Deltas stay single-attempt
    // (no blind retry); only terminals keep the bounded retry below.
    const run = this.tail.then(() => postTerminal(this.send, body, terminal, this.log))
    this.tail = run.then(() => undefined, () => undefined)
    return run
  }
}

// The server treats a repeat terminal for a settled id as a successful no-op.
// Keep deltas single-attempt and retain their existing fetch deadline behavior:
// an unread response may already have appended text, and a new deadline could
// silently drop a slow delta before the terminal reports success.
async function postTerminal(send: Send, body: string, terminal: boolean, log: (message: string) => void): Promise<boolean> {
  const backoff = terminal ? [0, 100, 300] : [0]
  for (const ms of backoff) {
    if (ms) await new Promise<void>((resolve) => setTimeout(resolve, ms))
    try {
      const response = await send(body, terminal ? AbortSignal.timeout(3000) : undefined)
      if (response.ok) return true
      log(`emit failed: HTTP ${response.status}`)
      if (response.status !== 408 && response.status !== 429 && response.status < 500) return false
    } catch (error) {
      log(`emit failed: ${String(error)}`)
    }
  }
  return false
}

export function agentJobsUrl(server: string, model: string, failedTerminal?: string): string {
  const query = new URLSearchParams({ model })
  if (failedTerminal !== undefined) query.set('failedTerminal', failedTerminal)
  return `${server}/agent/jobs?${query}`
}
