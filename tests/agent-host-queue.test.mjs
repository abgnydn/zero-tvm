#!/usr/bin/env node
// AGENT-HOST-QUEUE-TEST — a host must not drop a server-serialized job as "busy".
//
//   node tests/agent-host-queue.test.mjs
//
// The server dispatches the next queued job as soon as it receives the previous
// job's done POST (agent-server.mjs finishJob -> pumpQueue). The host POSTs
// done, then clears its busy flag in finally — so the next SSE job can arrive
// while the host is still awaiting the done POST response (busy still true).
// The old agent-host rejected that job with "busy..." and the server surfaced a
// 400 to the client, dropping a legitimately serialized request. The fixed host
// queues locally and runs after the current job finishes.
//
// No browser, no GPU, no weights: fake host speaks the same SSE/emit contract
// as agent-host.ts.

import { spawn } from 'node:child_process'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import http from 'node:http'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')

let failed = 0
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(56)} ${detail}`)
  if (!ok) failed++
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function until(fn, ms, what) {
  const t0 = Date.now()
  for (;;) {
    try { if (await fn()) return } catch { /* not up yet */ }
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`)
    await sleep(100)
  }
}
function post(BASE, path, body) {
  return fetch(`${BASE}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
}
const emit = (BASE, msg) => post(BASE, '/agent/emit', msg).then((r) => r.json())

function startServer(port) {
  const srv = spawn('node', [resolve(ROOT, 'scripts/agent-server.mjs')], {
    env: { ...process.env, PORT: String(port) },
    stdio: ['ignore', 'ignore', 'inherit'],
  })
  return { srv, BASE: `http://127.0.0.1:${port}` }
}

// Fake host mirrors agent-host.ts. When rejectOnBusy=true it reproduces the
// old bug; when false it uses the fixed local-queue behavior.
function fakeHost(BASE, { rejectOnBusy }) {
  const seen = []
  const localQueue = []
  let busy = false
  let buf = ''
  const run = (job) => {
    if (busy) {
      if (rejectOnBusy) {
        void emit(BASE, { type: 'error', id: job.id, message: 'busy: this tab serves one request at a time' })
        return
      }
      localQueue.push(job)
      return
    }
    busy = true
    void (async () => {
      try {
        await sleep(30) // generation
        // Post done; keep busy=true while awaiting response so the server's
        // next SSE dispatch (which happens before emit response) arrives during
        // the busy window. This is the deterministic race window.
        const p = emit(BASE, { id: job.id, type: 'done', text: `answer-${seen.indexOf(job.id) + 1}`, finishReason: 'stop', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } })
        await sleep(300)
        await p
      } finally {
        busy = false
        const next = localQueue.shift()
        if (next) run(next)
      }
    })()
  }
  const req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => {
    res.on('data', (c) => {
      buf += c.toString()
      let i
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const frame = buf.slice(0, i); buf = buf.slice(i + 2)
        for (const line of frame.split('\n')) {
          if (!line.startsWith('data: ')) continue
          let job; try { job = JSON.parse(line.slice(6)) } catch { continue }
          if (!job?.id) continue
          seen.push(job.id)
          run(job)
        }
      }
    })
  })
  return { close: () => req.destroy(), get seen() { return seen } }
}

async function scenario(rejectOnBusy, port) {
  const { srv, BASE } = startServer(port)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const host = fakeHost(BASE, { rejectOnBusy })
    await sleep(300)
    // Two pipelined requests: server serializes; host sees the second during busy window.
    const p1 = post(BASE, '/v1/chat/completions', { messages: [{ role: 'user', content: 'one' }] }).then(async r => ({ status: r.status, body: await r.json() }))
    const p2 = post(BASE, '/v1/chat/completions', { messages: [{ role: 'user', content: 'two' }] }).then(async r => ({ status: r.status, body: await r.json() }))
    const results = await Promise.all([p1, p2])
    await sleep(800)
    const h = await (await fetch(`${BASE}/health`)).json()
    host.close()
    return { results, health: h, seen: host.seen.length }
  } finally {
    srv.kill()
  }
}

// RED baseline: old host behavior (reject on busy) drops the serialized second job.
{
  const r = await scenario(true, 8894)
  const dropped = r.results.some(x => x.status === 400 && /busy/i.test(x.body?.error?.message || ''))
  check('RED: old busy-reject drops serialized job (baseline)', dropped, `statuses ${r.results.map(x=>x.status).join(',')} err=${JSON.stringify(r.results.find(x=>x.status===400)?.body?.error?.message || '')}`)
  check('RED: queue still drains after drop', r.health.queued === 0 && r.health.pending === 0, JSON.stringify(r.health))
}

// GREEN: fixed host behavior (local queue) serves both jobs.
{
  const r = await scenario(false, 8893)
  check('GREEN: both requests succeed (no spurious busy)', r.results.every(x => x.status === 200), `statuses ${r.results.map(x=>x.status).join(',')}`)
  check('GREEN: both requests get answers', r.results.every(x => typeof x.body?.choices?.[0]?.message?.content === 'string'), JSON.stringify(r.results.map(x=>x.body?.choices?.[0]?.message?.content)))
  check('GREEN: host saw both jobs', r.seen === 2, `${r.seen} jobs`)
  check('GREEN: queue drains to zero', r.health.queued === 0 && r.health.pending === 0 && r.health.active === null, JSON.stringify(r.health))
}

console.log(failed ? '\nHOST QUEUE BROKEN' : '\nserialized jobs survive host busy window')
process.exit(failed ? 1 : 0)
