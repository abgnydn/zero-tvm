// Node only: real agent-server and host emitter/queue, stand-in generation.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { setTimeout as delay } from 'node:timers/promises'
import { test } from 'node:test'
import { Emitter, agentJobsUrl } from '../src/zero-tvm/agent-host-emitter.ts'
import { HostJobQueue } from '../src/zero-tvm/agent-host-queue.ts'

const port = process.env.TERMINAL_TEST_PORT ?? '18867'
const base = `http://127.0.0.1:${port}`
const jsonHeaders = { 'content-type': 'application/json' }
const health = async () => (await fetch(`${base}/health`, { signal: AbortSignal.timeout(1000) })).json()

async function until(check, label) {
  const end = Date.now() + 3000
  while (Date.now() < end) {
    if (await check()) return
    await delay(15)
  }
  assert.fail(`Timed out: ${label}`)
}

async function connect(signal, failedTerminal) {
  const response = await fetch(agentJobsUrl(base, 'zero-tvm', failedTerminal), { signal })
  assert.equal(response.status, 200)
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  return async function nextJob() {
    for (;;) {
      const end = buffer.indexOf('\n\n')
      if (end >= 0) {
        const frame = buffer.slice(0, end)
        buffer = buffer.slice(end + 2)
        if (frame.startsWith('data: ')) return JSON.parse(frame.slice(6))
        continue
      }
      const { done, value } = await reader.read()
      assert.equal(done, false, 'SSE ended before the next job')
      buffer += decoder.decode(value, { stream: true })
    }
  }
}

function complete(text, { stream = false, signal = AbortSignal.timeout(5000) } = {}) {
  return fetch(`${base}/v1/chat/completions`, {
    method: 'POST', headers: jsonHeaders, signal,
    body: JSON.stringify({ messages: [{ role: 'user', content: text }], stream }),
  })
}

function deliver(body, signal) {
  return fetch(`${base}/agent/emit`, { method: 'POST', headers: jsonHeaders, body, signal })
}

test('terminal delivery against the real Node server', { timeout: 25000 }, async (t) => {
  const server = spawn(process.execPath, ['scripts/agent-server.mjs'], {
    env: { ...process.env, PORT: port }, stdio: 'inherit',
  })
  t.after(() => server.kill())
  await until(async () => { try { return (await health()).ok } catch { return false } }, 'startup')

  // Red/green controls for terminal-overtake. A timer-fired delta whose send
  // is still held must reach the server BEFORE the terminal: run() calls
  // flush() with an empty buffer and then posts done, and the old flush()
  // returned immediately, letting done end the stream without the held text.
  for (const mode of ['first timer batch delayed', 'second timer batch delayed']) {
    await t.test(`terminal waits after ${mode}`, { timeout: 6000 }, async () => {
      const link = new AbortController()
      let openGate
      const gate = new Promise((resolve) => { openGate = resolve })
      let signalStarted0
      let signalStarted1
      const started0 = new Promise((resolve) => { signalStarted0 = resolve })
      const started1 = new Promise((resolve) => { signalStarted1 = resolve })
      const gated = (current) =>
        (mode === 'first timer batch delayed' && current === 0)
        || (mode === 'second timer batch delayed' && current === 1)
      let batchIndex = 0
      try {
        const next = await connect(link.signal)
        const client = complete('two batches', { stream: true })
        void client.catch(() => {})
        const { id } = await next()
        const calls = []
        const emit = new Emitter(id, async (body, signal) => {
          const { type } = JSON.parse(body)
          calls.push(type)
          if (type === 'delta') {
            const current = batchIndex++
            if (current === 0) signalStarted0()
            else signalStarted1()
            if (gated(current)) await gate   // hold the send before it is issued
          }
          return deliver(body, signal)
        }, assert.fail)
        emit.push('first batch')
        await started0
        if (mode === 'second timer batch delayed') {
          emit.push('second batch')
          await started1
        }
        // Match agent-host run(): flush with an empty buffer, then post done.
        const finishing = (async () => {
          await emit.flush()
          return emit.post({ type: 'done', finishReason: 'stop' })
        })()
        await Promise.resolve()
        const doneStartedEarly = calls.includes('done')
        // Red path: the terminal went out while the delta was still gated.
        if (doneStartedEarly) await finishing
        openGate()
        assert.equal(await finishing, true, 'terminal delivered')
        assert.equal(doneStartedEarly, false, 'terminal did not overtake the pending delta')
        const stream = await (await client).text()
        assert.equal(stream.match(/first batch/g)?.length ?? 0, 1, 'client received the first batch')
        assert.equal(stream.match(/second batch/g)?.length ?? 0,
          mode === 'first timer batch delayed' ? 0 : 1, 'later batch behavior')
        assert.equal(stream.match(/\[DONE\]/g)?.length, 1, 'exactly one terminal frame')
        assert.equal(calls.at(-1), 'done', 'terminal sent after the active batch')
      } finally {
        openGate()
        link.abort()
        await until(async () => !(await health()).tabConnected, 'host disconnected')
      }
    })
  }

  for (const mode of ['lost request', 'lost response', 'lost delta ACK', 'cancelled client', 'error terminal', 'exhausted retries', 'permanent rejection', 'all responses lost']) {
    await t.test(mode, { timeout: 6000 }, async () => {
      const link = new AbortController()
      const recoveredLink = new AbortController()
      const client = new AbortController()
      const q = new HostJobQueue()
      const attempts = []
      const deltaSignals = []
      const acks = []
      const logs = []
      const streaming = ['lost response', 'cancelled client', 'permanent rejection'].includes(mode)
      try {
        let next = await connect(link.signal)
        const a = complete('A', { stream: streaming, signal: mode === 'cancelled client' ? client.signal : undefined })
        // The client may be aborted before response headers; observe rejection immediately.
        void a.catch(() => {})
        const first = await next()
        assert.equal(q.accept(first), 'start')
        const b = complete('B')
        void b.catch(() => {})
        await until(async () => (await health()).queued === 1, 'B queued')
        let queuedB
        let queuedDecision
        let lossSnapshot
        const emit = new Emitter(first.id, async (body, signal) => {
          const { type } = JSON.parse(body)
          attempts.push(body)
          if (type === 'delta') {
            deltaSignals.push(signal)
            if (mode === 'lost delta ACK') {
              const response = await deliver(body, signal)
              await response.json()
              throw new Error('delta acknowledgment lost')
            }
            const response = await deliver(body, signal)
            if (mode === 'lost response') {
              await response.json()
              throw new Error('delta acknowledgment lost')
            }
            return response
          }
          if (mode === 'exhausted retries') throw new Error('transport unavailable')
          if (mode === 'permanent rejection') return { ok: false, status: 403 }
          if (mode === 'all responses lost') {
            acks.push(await (await deliver(body, signal)).json())
            throw new Error('all acknowledgments lost')
          }
          if (attempts.filter((s) => JSON.parse(s).type !== 'delta').length === 1) {
            if (mode === 'lost response') {
              acks.push(await (await deliver(body, signal)).json())
              queuedB = await next()
              queuedDecision = q.accept(queuedB)
            } else {
              lossSnapshot = await health()
              if (mode === 'lost request') {
                // Respect the production fetch deadline while withholding the
                // request entirely. Removing the deadline strands this test.
                await new Promise((_, reject) => {
                  if (signal.aborted) reject(signal.reason)
                  else signal.addEventListener('abort', () => reject(signal.reason), { once: true })
                })
              }
            }
            throw new Error('injected loss')
          }
          const response = await deliver(body, signal)
          acks.push(await response.json())
          return response
        }, (message) => logs.push(message))
        emit.push('one delta')
        await emit.flush()
        assert.deepEqual(deltaSignals, [undefined], 'delta uses one send with no terminal deadline')
        if (mode === 'cancelled client') {
          const body = (await a).text()
          client.abort()
          await assert.rejects(body, { name: 'AbortError' })
          assert.equal((await health()).active, first.id.slice(0, 8), 'cancellation does not free engine slot')
        }
        const terminal = mode === 'cancelled client' || mode === 'error terminal'
          ? { type: 'error', message: 'engine error' }
          : { type: 'done', text: 'final', finishReason: 'stop' }
        const delivered = await emit.post(terminal)
        const terminalAttempts = attempts.filter((s) => JSON.parse(s).type !== 'delta')
        assert.equal(attempts.length - terminalAttempts.length, 1, 'delta sent once')
        assert.equal(new Set(terminalAttempts).size, 1, 'terminal bytes identical')
        const exhausted = ['exhausted retries', 'permanent rejection', 'all responses lost'].includes(mode)
        assert.equal(delivered, !exhausted, 'terminal delivery result')
        assert.equal(terminalAttempts.length, exhausted ? (mode === 'permanent rejection' ? 1 : 3) : 2)
        assert.ok(logs.length >= 1, 'delivery failure is visible')
        const ok = { ok: true }
        const duplicate = { ok: true, unknown: true }
        if (mode === 'lost response') {
          assert.equal(queuedDecision, 'queued', 'B arrived before A could release the local slot')
          assert.deepEqual(acks, [ok, duplicate])
        } else if (mode === 'all responses lost') {
          assert.deepEqual(acks, [ok, duplicate, duplicate])
        } else if (!exhausted) {
          assert.equal(lossSnapshot.tabConnected, true)
          assert.equal(lossSnapshot.active, first.id.slice(0, 8))
          assert.equal(lossSnapshot.pending, 1)
          assert.equal(lossSnapshot.queued, 1)
          assert.deepEqual(acks, [ok])
        }
        const nextLocal = q.finish(first.id, delivered)
        assert.equal(nextLocal, queuedB ?? null)
        if (exhausted) {
          link.abort()
          next = await connect(recoveredLink.signal, first.id)
        }
        const second = nextLocal ?? await next()
        assert.notEqual(second.id, first.id, 'no same-ID generation on recovery')
        assert.equal(second.messages[0].content, 'B')
        assert.equal(q.accept(second), 'start')
        const deliveredB = await new Emitter(second.id, deliver, assert.fail).post({ type: 'done', text: 'B done' })
        assert.equal(deliveredB, true)
        q.finish(second.id, deliveredB)
        assert.equal((await (await b).json()).choices[0].message.content, 'B done')
        if (mode !== 'cancelled client') {
          const result = await a
          if (mode === 'permanent rejection') {
            const body = await result.text()
            assert.match(body, /"error":\{"message":"terminal delivery failed/)
            assert.equal(body.match(/\[DONE\]/g)?.length, 1)
          } else if (mode === 'exhausted retries') {
            assert.equal(result.status, 400)
            assert.match(await result.text(), /terminal delivery failed/i)
          } else if (mode === 'error terminal') {
            assert.equal(result.status, 400)
            assert.match(await result.text(), /engine error/)
          } else if (streaming) {
            const body = await result.text()
            assert.equal(body.match(/one delta/g)?.length, 1)
            assert.equal(body.match(/\[DONE\]/g)?.length, 1)
          } else {
            assert.equal((await result.json()).choices[0].message.content, 'final')
          }
        }
        const { pending, queued, active } = await health()
        assert.deepEqual({ pending, queued, active }, { pending: 0, queued: 0, active: null })
      } finally {
        link.abort()
        recoveredLink.abort()
        client.abort()
        await until(async () => !(await health()).tabConnected, 'host disconnected')
      }
    })
    // A failing case may leave the baseline server's active slot stranded.
    if ((await health()).active !== null) break
  }

  // Incomplete-stream protocol controls. The host reports its ATTEMPTED delta
  // count on the done terminal; the server compares it with the deltas it
  // actually received and errors the job explicitly on a mismatch, instead of
  // completing a reply whose text never arrived. Attempted (not acknowledged)
  // is the count that keeps a lost ACK after delivery complete. No retries are
  // involved: the serial tail from #24 already settles every delta before the
  // terminal is sent, so the count is exact.
  await t.test('normal stream control returns full text', { timeout: 6000 }, async () => {
    const link = new AbortController()
    try {
      const next = await connect(link.signal)
      const client = complete('normal', { stream: true })
      void client.catch(() => {})
      const { id } = await next()
      const emit = new Emitter(id, deliver, assert.fail)
      emit.push('normal full text')
      await emit.flush()
      assert.equal(await emit.post({ type: 'done', text: 'normal full text', finishReason: 'stop' }), true)
      const body = await (await client).text()
      assert.equal(body.match(/normal full text/g)?.length, 1, body)
      assert.equal(body.match(/\[DONE\]/g)?.length, 1, body)
      assert.ok(!/incomplete/.test(body), body)
    } finally {
      link.abort()
      await until(async () => !(await health()).tabConnected, 'host disconnected')
    }
  })

  await t.test('normal nonstream control returns full content', { timeout: 6000 }, async () => {
    const link = new AbortController()
    try {
      const next = await connect(link.signal)
      const client = complete('nonstream')
      void client.catch(() => {})
      const { id } = await next()
      const emit = new Emitter(id, deliver, assert.fail)
      emit.push('nonstream full text')
      await emit.flush()
      assert.equal(await emit.post({ type: 'done', text: 'nonstream full text', finishReason: 'stop' }), true)
      const res = await client
      assert.equal(res.status, 200)
      const body = await res.json()
      assert.equal(body.choices[0].message.content, 'nonstream full text')
      assert.equal(body.choices[0].finish_reason, 'stop')
    } finally {
      link.abort()
      await until(async () => !(await health()).tabConnected, 'host disconnected')
    }
  })

  await t.test('lost delta request reports an explicit incomplete stream', { timeout: 6000 }, async () => {
    const link = new AbortController()
    const logs = []
    let ack
    try {
      const next = await connect(link.signal)
      const client = complete('lost-request', { stream: true })
      void client.catch(() => {})
      const { id } = await next()
      const emit = new Emitter(id, async (body, signal) => {
        const { type } = JSON.parse(body)
        if (type === 'delta') throw new Error('request never sent') // lost BEFORE delivery
        const res = await deliver(body, signal)
        ack = await res.json()
        return res
      }, (m) => logs.push(m))
      emit.push('ghost text')
      await emit.flush()
      assert.equal(await emit.post({ type: 'done', text: 'ghost text', finishReason: 'stop' }), true)
      // The reply must not be a clean empty success.
      const body = await (await client).text()
      assert.match(body, /zero-tvm error: incomplete stream/, body)
      assert.equal(body.match(/\[DONE\]/g)?.length, 1, body)
      assert.equal(ack?.incomplete, true, `emit ack must flag incomplete: ${JSON.stringify(ack)}`)
      assert.equal(ack?.expected, 1, JSON.stringify(ack))
      assert.equal(ack?.received, 0, JSON.stringify(ack))
      assert.ok(logs.length >= 1, 'lost delta is visible on the host')
    } finally {
      link.abort()
      await until(async () => !(await health()).tabConnected, 'host disconnected')
    }
  })

  await t.test('lost delta request leaves nonstream content intact', { timeout: 6000 }, async () => {
    const link = new AbortController()
    const logs = []
    try {
      const next = await connect(link.signal)
      const client = complete('lost-request-nonstream')
      void client.catch(() => {})
      const { id } = await next()
      const emit = new Emitter(id, async (body, signal) => {
        const { type } = JSON.parse(body)
        if (type === 'delta') throw new Error('request never sent')
        return deliver(body, signal)
      }, (m) => logs.push(m))
      emit.push('delta-only text') // lost: never reaches the server
      await emit.flush()
      // Nonstream content is carried by the terminal itself (`done.text ?? text`),
      // so a lost delta must not change the reply (behaviour kept as-is).
      assert.equal(await emit.post({ type: 'done', text: 'terminal text', finishReason: 'stop' }), true)
      const res = await client
      assert.equal(res.status, 200)
      const body = await res.json()
      assert.equal(body.choices[0].message.content, 'terminal text')
      assert.equal(body.choices[0].finish_reason, 'stop')
      assert.ok(logs.length >= 1, 'lost delta is visible on the host')
    } finally {
      link.abort()
      await until(async () => !(await health()).tabConnected, 'host disconnected')
    }
  })

  await t.test('lost delta ACK after delivery still returns full text', { timeout: 6000 }, async () => {
    const link = new AbortController()
    const logs = []
    let ack
    try {
      const next = await connect(link.signal)
      const client = complete('lost-ack', { stream: true })
      void client.catch(() => {})
      const { id } = await next()
      const emit = new Emitter(id, async (body, signal) => {
        const { type } = JSON.parse(body)
        if (type === 'delta') {
          const res = await deliver(body, signal) // server receives it...
          await res.json()
          throw new Error('ack lost')             // ...but the response is lost
        }
        const res = await deliver(body, signal)
        ack = await res.json()
        return res
      }, (m) => logs.push(m))
      emit.push('ack lost text')
      await emit.flush()
      assert.equal(await emit.post({ type: 'done', text: 'ack lost text', finishReason: 'stop' }), true)
      assert.deepEqual(ack, { ok: true }, JSON.stringify(ack))
      const body = await (await client).text()
      assert.equal(body.match(/ack lost text/g)?.length, 1, body)
      assert.ok(!/incomplete/.test(body), body)
      assert.equal(body.match(/\[DONE\]/g)?.length, 1, body)
      assert.ok(logs.length >= 1, 'lost ack is visible on the host')
    } finally {
      link.abort()
      await until(async () => !(await health()).tabConnected, 'host disconnected')
    }
  })
})
