/**
 * Resume contract for `fetchBufWithRetry` (weight-loader.ts).
 *
 * A pre-header fetch failure during a Range resume must NOT discard the bytes
 * already received: the retry log tells the user "resuming at X MB" and the
 * next attempt must carry `Range` again. A Range-hostile transport — two
 * consecutive pre-header failures on ranged attempts — must still fall back
 * to a plain request (the behaviour the original code preserved by clearing
 * progress on EVERY pre-header failure; the defect this pins).
 *
 * No network, no GPU, no weights: fetch is scripted per scenario.
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import { fetchBufWithRetry } from '../../src/zero-tvm/weight-loader.ts'

const URL_UNDER_TEST = 'https://hf.example/shard.bin'
const ORIGINAL = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7])
const RANGED = 'bytes=4-'

type StepResult = { response: Response; served: number }
type Step = (range: string | undefined) => StepResult

const stream4: Step = () => {
  // Pull-based so the first read() delivers 4 bytes BEFORE the connection
  // "dies": controller.error() in start() would discard an enqueued chunk
  // (the stream spec clears the queue on error) and never exercise the
  // partial-progress path at all.
  let delivered = false
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (!delivered) {
        delivered = true
        controller.enqueue(new Uint8Array([0, 1, 2, 3]))
      } else {
        controller.error(new TypeError('network reset'))
      }
    },
  })
  return {
    response: new Response(stream, { status: 200, headers: { 'content-length': '8' } }),
    served: 4,
  }
}

/** Pre-header transport failure regardless of Range. */
const preHeaderFail: Step = () => {
  throw new TypeError('Failed to fetch')
}

/** Ranged request answers 206 with the tail; a plain request answers the whole file. */
const rangedOrFull: Step = (range) =>
  range === RANGED
    ? {
        response: new Response(new Uint8Array([4, 5, 6, 7]), {
          status: 206,
          headers: { 'content-length': '4', 'content-range': 'bytes 4-7/8' },
        }),
        served: 4,
      }
    : {
        response: new Response(ORIGINAL.slice(), {
          status: 200,
          headers: { 'content-length': '8' },
        }),
        served: 8,
      }

/** Range-hostile: ranged requests fail pre-header, a plain request succeeds. */
const rangedRejectOrFull: Step = (range) => {
  if (range === RANGED) throw new TypeError('Failed to fetch')
  return rangedOrFull(range)
}

function script(steps: Step[]) {
  const ranges: Array<string | undefined> = []
  let served = 0
  const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
    const headers = init?.headers as Record<string, string> | undefined
    const range = headers?.Range
    ranges.push(range)
    const step =
      steps[ranges.length - 1] ??
      ((r: string | undefined) => rangedOrFull(r))
    const { response, served: n } = step(range)
    served += n
    return response
  })
  vi.stubGlobal('fetch', fetchMock)
  return { ranges, served: () => served }
}

describe('fetchBufWithRetry resume contract', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it(
    'keeps partial progress across a pre-header failure during a Range resume',
    { timeout: 15000 },
    async () => {
      const s = script([stream4, preHeaderFail, rangedOrFull])
      const result = await fetchBufWithRetry(URL_UNDER_TEST)
      // After the pre-header failure the resume attempt must still be ranged;
      // on the current code the partial bytes were dropped, so call 3 is plain.
      expect(s.ranges).toEqual([undefined, RANGED, RANGED])
      expect(new Uint8Array(result)).toEqual(ORIGINAL)
    },
  )

  it(
    'never serves a byte twice while resuming',
    { timeout: 15000 },
    async () => {
      const s = script([stream4, preHeaderFail, rangedOrFull])
      await fetchBufWithRetry(URL_UNDER_TEST)
      // 4 (streamed) + 4 (resumed tail) = 8. On the current code the retry
      // restarts from byte 0 and serves 4 + 8 = 12.
      expect(s.served()).toBe(8)
    },
  )

  it(
    'falls back to a plain request after two consecutive ranged pre-header failures',
    { timeout: 15000 },
    async () => {
      const s = script([stream4, rangedRejectOrFull, rangedRejectOrFull, rangedRejectOrFull])
      const result = await fetchBufWithRetry(URL_UNDER_TEST)
      // Two ranged attempts, then plain — the original proxy fallback,
      // preserved instead of being triggered by the very first failure.
      expect(s.ranges).toEqual([undefined, RANGED, RANGED, undefined])
      expect(new Uint8Array(result)).toEqual(ORIGINAL)
    },
  )

  it(
    'reserves the final attempt for a plain restart when the budget is nearly spent',
    { timeout: 20000 },
    async () => {
      // Budget regression (owner-reported): with retries=4 the sequence
      // plain-fail, plain-fail, 4-byte stream, Range-hostile pre-header
      // failure COMPLETED on the pre-#26 code — it cleared the bytes on
      // that first ranged failure, so the last attempt went plain and
      // succeeded. A candidate that keeps the bytes spends the final
      // attempt on a doomed ranged retry and exhausts the budget instead.
      const s = script([preHeaderFail, preHeaderFail, stream4, rangedRejectOrFull, rangedRejectOrFull])
      const result = await fetchBufWithRetry(URL_UNDER_TEST, undefined, undefined, 4)
      expect(new Uint8Array(result)).toEqual(ORIGINAL)
      expect(s.ranges).toEqual([undefined, undefined, undefined, RANGED, undefined])
    },
  )

  it(
    'completes a Range-hostile resume when only one ranged retry fits the budget',
    { timeout: 15000 },
    async () => {
      // retries=2: stream dies at 4 bytes, the single ranged retry is
      // Range-hostile. The baseline cleared and completed on the final
      // plain attempt; keeping the bytes for one more ranged try leaves no
      // budget for any plain fallback.
      const s = script([stream4, rangedRejectOrFull, rangedRejectOrFull])
      const result = await fetchBufWithRetry(URL_UNDER_TEST, undefined, undefined, 2)
      expect(new Uint8Array(result)).toEqual(ORIGINAL)
      expect(s.ranges).toEqual([undefined, RANGED, undefined])
    },
  )
})
