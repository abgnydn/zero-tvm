/**
 * Client stop-sequence filter for streamed generation.
 *
 * Holds back only the smallest ambiguous suffix that could become a stop
 * sequence once more tokens arrive. Without this, a producer emits the chunk
 * containing a stop string before it can detect/trim it, so streaming clients
 * see the stop sequence even though the final text is trimmed.
 *
 * No DOM/GPU deps — used by agent-host and agent-native.
 */

export interface StopPushResult {
  /** Safe text to emit now (never contains a stop sequence). */
  emit: string
  /** The stop string that matched, or null. */
  stop: string | null
}

export interface StopFilter {
  /** Feed one decoded piece. Returns text safe to emit and any stop hit. */
  push(piece: string): StopPushResult
  /** Flush buffered suffix when generation ended without a stop hit. */
  flush(): string
  /** Matched stop string, if any. */
  readonly hit: string | null
  /** Full visible output (excludes stop sequence and anything after it). */
  readonly visible: string
}

export function createStopFilter(stopStrs: readonly string[] | null | undefined): StopFilter {
  const stops = (stopStrs ?? []).filter((s): s is string => typeof s === 'string' && s.length > 0)
  const maxLen = stops.reduce((m, s) => Math.max(m, s.length), 0)
  let buf = ''
  let out = ''
  let hit: string | null = null

  const holdLen = (): number => {
    if (maxLen <= 1) return 0
    // Keep the longest suffix of buf that is a prefix of any stop string.
    let hold = 0
    const limit = Math.min(buf.length, maxLen - 1)
    for (let k = limit; k > 0; k--) {
      const suffix = buf.slice(buf.length - k)
      if (stops.some((s) => s.startsWith(suffix))) { hold = k; break }
    }
    return hold
  }

  return {
    push(piece: string): StopPushResult {
      if (hit) return { emit: '', stop: hit }
      if (!piece) return { emit: '', stop: null }
      if (stops.length === 0) { out += piece; return { emit: piece, stop: null } }
      buf += piece
      // Earliest valid stop occurrence in the buffered window.
      let bestIdx = -1
      let bestStop: string | null = null
      for (const s of stops) {
        const idx = buf.indexOf(s)
        if (idx === -1) continue
        if (bestIdx === -1 || idx < bestIdx || (idx === bestIdx && (bestStop === null || s.length > bestStop.length))) {
          bestIdx = idx
          bestStop = s
        }
      }
      if (bestStop !== null && bestIdx !== -1) {
        const emit = buf.slice(0, bestIdx)
        out += emit
        hit = bestStop
        buf = ''
        return { emit, stop: hit }
      }
      const hold = holdLen()
      const safeEnd = buf.length - hold
      if (safeEnd <= 0) return { emit: '', stop: null }
      const emit = buf.slice(0, safeEnd)
      buf = buf.slice(safeEnd)
      out += emit
      return { emit, stop: null }
    },
    flush(): string {
      if (hit) return ''
      if (!buf) return ''
      // No stop matched; emit everything still buffered.
      // (A stop could still be present in theory if caller forgot to check push,
      // but push already checks. Keep defensive.)
      for (const s of stops) {
        const idx = buf.indexOf(s)
        if (idx !== -1) {
          const emit = buf.slice(0, idx)
          out += emit
          hit = s
          buf = ''
          return emit
        }
      }
      const emit = buf
      out += emit
      buf = ''
      return emit
    },
    get hit() { return hit },
    get visible() { return out },
  }
}

/**
 * Producer loop used by agent-host and agent-native.
 * Emits only text that is provably not part of a stop sequence; holds back the
 * minimal ambiguous suffix when a stop could span chunk boundaries.
 */
export async function streamTokensWithStops(opts: {
  pieces: Iterable<string> | AsyncIterable<string>
  stopStrs: readonly string[] | null | undefined
  onEmit: (text: string) => void
}): Promise<{ visible: string; stop: string | null }> {
  const filter = createStopFilter(opts.stopStrs)
  for await (const piece of opts.pieces) {
    const r = filter.push(piece)
    if (r.emit) opts.onEmit(r.emit)
    if (r.stop) return { visible: filter.visible, stop: r.stop }
  }
  const tail = filter.flush()
  if (tail) opts.onEmit(tail)
  return { visible: filter.visible, stop: filter.hit }
}
