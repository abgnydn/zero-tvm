/**
 * Client stop-sequence must not leak into streamed deltas.
 *
 * Real imports: streamTokensWithStops (producer loop wired into agent-host and
 * agent-native) + Emitter (real delta batching/POST path). The test captures
 * actual emitted delta bodies from Emitter.
 *
 * No GPU, no network, no weights.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { streamTokensWithStops } from '../../src/zero-tvm/stop-sequence.ts'
import { Emitter } from '../../src/zero-tvm/agent-host-emitter.ts'

type Sent = { type: string; text?: string; hostDeltas?: number; finishReason?: string }
function capturingEmitter() {
  const bodies: Sent[] = []
  const send = async (body: string) => { bodies.push(JSON.parse(body) as Sent); return { ok: true, status: 200 } }
  const emit = new Emitter('job1', send, () => {})
  const deltas = () => bodies.filter((b) => b.type === 'delta').map((b) => b.text ?? '')
  const done = () => bodies.find((b) => b.type === 'done')
  return { emit, bodies, deltas, done }
}

async function runProducer(pieces: string[], stopStrs: string[]) {
  const { emit, deltas, done } = capturingEmitter()
  const r = await streamTokensWithStops({
    pieces,
    stopStrs,
    onEmit: (text) => emit.push(text),
  })
  await emit.flush()
  await emit.post({ type: 'done', text: r.visible, finishReason: 'stop' } as any)
  return { deltas: deltas(), done: done(), visible: r.visible, hit: r.stop }
}

describe('streamTokensWithStops (real producer + real Emitter deltas)', () => {
  afterEach(() => { vi.useRealTimers() })

  it('does not leak a full stop inside one piece (trailing bytes discarded)', async () => {
    const r = await runProducer(['hello END world'], ['END'])
    expect(r.deltas.join('')).toBe('hello ')
    expect(r.deltas.join('')).not.toContain('END')
    expect(r.visible).toBe('hello ')
    expect(r.done?.text).toBe('hello ')
    expect(r.hit).toBe('END')
  })

  it('does not leak a stop split across chunk boundaries', async () => {
    const r = await runProducer(['hello WO', 'RLD!'], ['WORLD'])
    expect(r.deltas.join('')).toBe('hello ')
    expect(r.deltas.join('')).not.toContain('WORLD')
    expect(r.visible).toBe('hello ')
    expect(r.done?.text).toBe('hello ')
    expect(r.hit).toBe('WORLD')
  })

  it('picks earliest valid occurrence across multiple stops', async () => {
    const r = await runProducer(['aab'], ['ab', 'aab'])
    expect(r.visible).toBe('')
    expect(r.deltas.join('')).toBe('')
    expect(r.hit).toBe('aab')
  })

  it('picks earliest occurrence when shorter stop appears earlier', async () => {
    const r = await runProducer(['xx', 'abENDyy'], ['END', 'ab'])
    expect(r.visible).toBe('xx')
    expect(r.deltas.join('')).toBe('xx')
    expect(r.hit).toBe('ab')
  })

  it('flushes buffered prefix on no-stop finish (no lost tail)', async () => {
    const r = await runProducer(['hello WOR'], ['WORLD'])
    expect(r.deltas.join('')).toBe('hello WOR')
    expect(r.visible).toBe('hello WOR')
    expect(r.done?.text).toBe('hello WOR')
    expect(r.hit).toBe(null)
  })

  it('empty stop list passes through unchanged', async () => {
    const r = await runProducer(['hello', ' world'], [])
    expect(r.deltas.join('')).toBe('hello world')
    expect(r.visible).toBe('hello world')
    expect(r.hit).toBe(null)
  })

  it('keeps done text aligned with streamed deltas (tool-call-safe visible text)', async () => {
    const r = await runProducer(['{"name":"x"}', '<|end|>'], ['<|end|>'])
    const streamed = r.deltas.join('')
    expect(streamed).toBe('{"name":"x"}')
    expect(r.done?.text).toBe(streamed)
    expect(r.visible).toBe(streamed)
  })
})
