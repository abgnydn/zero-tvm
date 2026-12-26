#!/usr/bin/env node
// AGENT-HOST-QUEUE-TEST — serialized jobs must survive the host busy window.
//
//   node tests/agent-host-queue.test.mjs
//
// No browser/GPU/weights. Uses real agent-server.mjs; fake host speaks the same
// SSE/emit contract as agent-host.ts.

import { spawn } from 'node:child_process'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import http from 'node:http'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
let failed = 0
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(62)} ${detail}`)
  if (!ok) failed++
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function until(fn, ms, what) {
  const t0 = Date.now()
  for (;;) {
    try { if (await fn()) return } catch {}
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`)
    await sleep(80)
  }
}
function post(BASE, path, body, opts = {}) {
  return fetch(`${BASE}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), ...opts })
}
const emit = (BASE, msg) => post(BASE, '/agent/emit', msg).then((r) => r.json())

function startServer(port) {
  const srv = spawn('node', [resolve(ROOT, 'scripts/agent-server.mjs')], {
    env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'ignore', 'inherit'],
  })
  return { srv, BASE: `http://127.0.0.1:${port}` }
}

// Fake host mirrors agent-host.ts FIXED behavior: local FIFO + dedupe by id.
function fakeHost(BASE) {
  const seen = []
  const events = [] // {type,id,at}
  const localQueue = []
  let busy = false
  let activeId = null
  let buf = ''
  let req = null
  let resRef = null

  const run = (job) => {
    if (activeId === job.id || localQueue.some((j) => j.id === job.id)) { events.push({ type: 'deduped', id: job.id }); return }
    if (busy) { localQueue.push(job); events.push({ type: 'queued-local', id: job.id }); return }
    busy = true
    activeId = job.id
    events.push({ type: 'start', id: job.id })
    void (async () => {
      try {
        await sleep(30)
        // Emit multiple deltas (must NOT free server slot).
        await emit(BASE, { id: job.id, type: 'delta', text: 'a' })
        await sleep(80)
        await emit(BASE, { id: job.id, type: 'delta', text: 'b' })
        await sleep(80)
        // Keep busy true across the done POST response window (race window).
        const p = emit(BASE, { id: job.id, type: 'done', text: `answer-${seen.indexOf(job.id) + 1}`, finishReason: 'stop', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } })
        await sleep(250)
        await p
        events.push({ type: 'done', id: job.id })
      } catch (e) {
        events.push({ type: 'emit-error', id: job.id, err: String(e) })
      } finally {
        busy = false
        activeId = null
        const next = localQueue.shift()
        if (next) run(next)
      }
    })()
  }

  const attach = () => {
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => {
      resRef = res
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
            events.push({ type: 'dispatch', id: job.id })
            run(job)
          }
        }
      })
    })
  }

  attach()
  return {
    close: () => { try { req?.destroy() } catch {} },
    reconnect: async () => { try { req?.destroy() } catch {}; buf = ''; await sleep(100); attach(); },
    get seen() { return seen },
    get events() { return events },
    get localQueueLen() { return localQueue.length },
    get busy() { return busy },
  }
}

const completion = (BASE, text, opts = {}) => post(BASE, '/v1/chat/completions', { messages: [{ role: 'user', content: text }] }, opts).then(async r => ({ status: r.status, body: await r.json() })).catch(e => ({ err: String(e?.name || e) }))
const health = async (BASE) => (await fetch(`${BASE}/health`)).json()

// 1) Multi-delta must NOT dispatch next queued job early; FIFO preserved.
{
  const { srv, BASE } = startServer(8894)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const host = fakeHost(BASE)
    await sleep(300)
    const p1 = completion(BASE, 'one')
    await until(async () => host.seen.length >= 1, 3000, 'A dispatched')
    const p2 = completion(BASE, 'two')
    // While A is still generating (deltas in flight), B must NOT be dispatched.
    await sleep(120) // after first delta window but before A done
    const dispatchedBeforeDone = host.events.filter(e => e.type === 'dispatch').length
    const aStarted = host.events.find(e => e.type === 'start')?.id
    const r = await Promise.all([p1, p2])
    await sleep(500)
    const h = await health(BASE)
    check('multi-delta: B not dispatched before A done', dispatchedBeforeDone === 1, `dispatches=${dispatchedBeforeDone} events=${JSON.stringify(host.events.map(e=>e.type+':'+e.id.slice(0,4)))}`)
    check('multi-delta: both requests 200', r.every(x => x.status === 200), `statuses ${r.map(x=>x.status).join(',')}`)
    check('multi-delta: FIFO answers', r[0].body?.choices?.[0]?.message?.content === 'answer-1' && r[1].body?.choices?.[0]?.message?.content === 'answer-2', JSON.stringify(r.map(x=>x.body?.choices?.[0]?.message?.content)))
    check('multi-delta: queue drains', h.queued === 0 && h.pending === 0 && h.active === null, JSON.stringify(h))
    host.close()
  } finally { srv.kill() }
}

// 2) Same-host reconnect while A active replays A; host dedupes (no double run).
{
  const { srv, BASE } = startServer(8893)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const host = fakeHost(BASE)
    await sleep(300)
    const p1 = completion(BASE, 'one')
    await until(async () => host.seen.length >= 1, 3000, 'A dispatched')
    // Reconnect while A is active; server should replay A, host should dedupe.
    await host.reconnect()
    await sleep(400)
    const r1 = await p1
    await sleep(400)
    const h = await health(BASE)
    const starts = host.events.filter(e => e.type === 'start').length
    const deduped = host.events.filter(e => e.type === 'deduped').length
    check('reconnect: A completes once', r1.status === 200 && r1.body?.choices?.[0]?.message?.content === 'answer-1', `status ${r1.status} body=${JSON.stringify(r1.body?.choices?.[0]?.message?.content)}`)
    check('reconnect: host did not start A twice', starts === 1, `starts=${starts} deduped=${deduped} events=${JSON.stringify(host.events.map(e=>e.type))}`)
    check('reconnect: duplicate dispatch was deduped or absent', deduped >= 1 || host.seen.filter((id,i)=>host.seen.indexOf(id)!==i).length === 0, `seen=${host.seen.length} deduped=${deduped}`)
    check('reconnect: queue drains', h.queued === 0 && h.pending === 0 && h.active === null, JSON.stringify(h))
    host.close()
  } finally { srv.kill() }
}

// 3) Disconnect/late terminal: queued streaming client aborts, active job's late done frees slot.
{
  const { srv, BASE } = startServer(8892)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const host = fakeHost(BASE)
    await sleep(300)
    const p1 = completion(BASE, 'one')
    await until(async () => host.seen.length >= 1, 3000, 'A dispatched')
    const ac = new AbortController()
    const p2 = post(BASE, '/v1/chat/completions', { messages: [{ role: 'user', content: 'two' }], stream: true }, { signal: ac.signal }).catch(e => ({ aborted: e.name }))
    await sleep(250)
    ac.abort()
    const r2 = await p2
    await sleep(200)
    const hMid = await health(BASE)
    // A still running; aborted B should be gone from queue.
    check('disconnect: aborted queued request drops from queue', hMid.queued === 0, JSON.stringify(hMid))
    const r1 = await p1
    await sleep(500)
    const h = await health(BASE)
    check('disconnect: active A still completes after queued abort', r1.status === 200, `status ${r1.status}`)
    check('disconnect: late terminal frees slot / queue drains', h.queued === 0 && h.pending === 0 && h.active === null, JSON.stringify(h))
    check('disconnect: client saw abort', r2.aborted === 'AbortError' || r2.err === 'AbortError' || r2.status === 200, JSON.stringify(r2).slice(0,120))
    host.close()
  } finally { srv.kill() }
}

// 4) Error path: host emits error for active job; next queued job still runs.
{
  const { srv, BASE } = startServer(8891)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    // Custom host: first job errors, second succeeds.
    const seen = []
    let buf = ''; let req = null; let busy = false; let activeId = null; const localQueue = []
    const run = (job) => {
      if (activeId === job.id || localQueue.some(j => j.id === job.id)) return
      if (busy) { localQueue.push(job); return }
      busy = true; activeId = job.id
      void (async () => {
        try {
          await sleep(30)
          if (seen.indexOf(job.id) === 0) {
            await emit(BASE, { id: job.id, type: 'error', message: 'boom' })
          } else {
            await emit(BASE, { id: job.id, type: 'done', text: 'ok-after-error', finishReason: 'stop', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } })
          }
        } finally { busy = false; activeId = null; const next = localQueue.shift(); if (next) run(next) }
      })()
    }
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => {
      res.on('data', (c) => { buf += c.toString(); let i; while ((i = buf.indexOf('\n\n')) >= 0) { const frame = buf.slice(0,i); buf = buf.slice(i+2); for (const line of frame.split('\n')) { if (!line.startsWith('data: ')) continue; let job; try { job = JSON.parse(line.slice(6)) } catch { continue } if (!job?.id) continue; seen.push(job.id); run(job) } } })
    })
    await sleep(300)
    const p1 = completion(BASE, 'one')
    await sleep(100)
    const p2 = completion(BASE, 'two')
    const r = await Promise.all([p1, p2])
    await sleep(400)
    const h = await health(BASE)
    check('error path: first request surfaces error', r[0].status === 400 && /boom/.test(r[0].body?.error?.message || ''), `status=${r[0].status} msg=${JSON.stringify(r[0].body?.error?.message)}`)
    check('error path: second request still succeeds (FIFO continues)', r[1].status === 200 && r[1].body?.choices?.[0]?.message?.content === 'ok-after-error', `status=${r[1].status} body=${JSON.stringify(r[1].body?.choices?.[0]?.message?.content)}`)
    check('error path: queue drains', h.queued === 0 && h.pending === 0 && h.active === null, JSON.stringify(h))
    try { req?.destroy() } catch {}
  } finally { srv.kill() }
}


// 5) Non-streaming active disconnect + late error terminal: server must not crash, slot freed.
{
  const { srv, BASE } = startServer(8890)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const seen = []
    let buf = ''; let req = null
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => {
      res.on('data', (c) => { buf += c.toString(); let i; while ((i = buf.indexOf('\n\n')) >= 0) { const frame = buf.slice(0,i); buf = buf.slice(i+2); for (const line of frame.split('\n')) { if (!line.startsWith('data: ')) continue; let job; try { job = JSON.parse(line.slice(6)) } catch { continue } if (!job?.id) continue; seen.push(job.id); /* do nothing: simulate host still working, then we'll emit late terminal */ } } })
    })
    await sleep(300)
    const ac = new AbortController()
    const p1 = post(BASE, '/v1/chat/completions', { messages: [{ role: 'user', content: 'one' }] }, { signal: ac.signal }).catch(e => ({ aborted: e.name || String(e) }))
    await until(async () => seen.length >= 1, 3000, 'A dispatched')
    // Disconnect client mid-run (non-streaming active).
    ac.abort()
    await sleep(200)
    // Host emits late error terminal after client disconnect.
    await emit(BASE, { id: seen[0], type: 'error', message: 'late boom' })
    await sleep(300)
    const hAfter = await health(BASE)
    // Server must survive and free slot; next request should work.
    const host2seen = []
    // connect a fresh host handler for B
    let buf2=''; let req2=null; let busy=false; let activeId=null; const localQueue=[]
    const run = (job) => { if (activeId===job.id || localQueue.some(j=>j.id===job.id)) return; if (busy){localQueue.push(job);return;} busy=true; activeId=job.id; void (async()=>{ try { await sleep(20); await emit(BASE,{id:job.id,type:'done',text:'after-late-error',finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}}) } finally { busy=false; activeId=null; const next=localQueue.shift(); if(next) run(next) } })() }
    req2 = http.get(`${BASE}/agent/jobs?model=queue-test`, (res)=>{ res.on('data',(c)=>{ buf2+=c.toString(); let i; while((i=buf2.indexOf('\n\n'))>=0){ const frame=buf2.slice(0,i); buf2=buf2.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; host2seen.push(job.id); run(job) } } }) })
    await sleep(200)
    const p2 = completion(BASE, 'two')
    const r2 = await p2
    await sleep(300)
    const h = await health(BASE)
    check('late error after non-streaming disconnect: slot freed', hAfter.queued === 0 && hAfter.pending === 0 && hAfter.active === null, JSON.stringify(hAfter))
    check('late error after non-streaming disconnect: server survives, next request ok', r2.status === 200 && r2.body?.choices?.[0]?.message?.content === 'after-late-error', `status=${r2.status} body=${JSON.stringify(r2.body?.choices?.[0]?.message?.content)}`)
    check('late error after non-streaming disconnect: queue drains', h.queued === 0 && h.pending === 0 && h.active === null, JSON.stringify(h))
    try { req?.destroy() } catch {}
    try { req2?.destroy() } catch {}
  } finally { srv.kill() }
}


// 6) Streaming queued abort: queue drops, handler settles, later requests work.
{
  const { srv, BASE } = startServer(8889)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const seen = []; let buf=''; let req=null
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => { res.on('data',(c)=>{ buf+=c.toString(); let i; while((i=buf.indexOf('\n\n'))>=0){ const frame=buf.slice(0,i); buf=buf.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; seen.push(job.id); void (async()=>{ await sleep(30); await emit(BASE,{id:job.id,type:'done',text:'ok',finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}}) })() } } }) })
    await sleep(300)
    const p1 = completion(BASE,'one')
    await until(async()=>seen.length>=1,3000,'A dispatched')
    const ac = new AbortController()
    const p2 = post(BASE,'/v1/chat/completions',{messages:[{role:'user',content:'two'}],stream:true},{signal:ac.signal}).catch(e=>({aborted:e.name||String(e)}))
    await sleep(250)
    ac.abort()
    await p2
    await sleep(200)
    const hMid = await health(BASE)
    const r1 = await p1
    await sleep(300)
    const p3 = completion(BASE,'three')
    const r3 = await p3
    const h = await health(BASE)
    check('stream queued abort: queue dropped', hMid.queued===0, JSON.stringify(hMid))
    check('stream queued abort: active completes', r1.status===200, `status=${r1.status}`)
    check('stream queued abort: later request works (handler settled)', r3.status===200, `status=${r3.status}`)
    check('stream queued abort: drains', h.queued===0 && h.pending===0 && h.active===null, JSON.stringify(h))
    try{req?.destroy()}catch{}
  } finally { srv.kill() }
}

// 7) Streaming active disconnect + late terminal: keep pending, slot freed by terminal.
{
  const { srv, BASE } = startServer(8888)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const seen = []; let buf=''; let req=null
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => { res.on('data',(c)=>{ buf+=c.toString(); let i; while((i=buf.indexOf('\n\n'))>=0){ const frame=buf.slice(0,i); buf=buf.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; seen.push(job.id) /* no auto-done */ } } }) })
    await sleep(300)
    const ac = new AbortController()
    // Start streaming request, then disconnect client while active.
    const p1 = post(BASE,'/v1/chat/completions',{messages:[{role:'user',content:'one'}],stream:true},{signal:ac.signal}).catch(e=>({aborted:e.name||String(e)}))
    await until(async()=>seen.length>=1,3000,'A dispatched')
    await sleep(100)
    ac.abort()
    await sleep(200)
    const hMid = await health(BASE)
    // late terminal from host
    await emit(BASE,{id:seen[0],type:'done',text:'late',finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}})
    await sleep(300)
    const hAfter = await health(BASE)
    // server must accept next request (slot freed)
    // reconnect a fresh host that answers
    let buf2=''; let req2=null
    req2 = http.get(`${BASE}/agent/jobs?model=queue-test`, (res)=>{ res.on('data',(c)=>{ buf2+=c.toString(); let i; while((i=buf2.indexOf('\n\n'))>=0){ const frame=buf2.slice(0,i); buf2=buf2.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; void (async()=>{ await sleep(20); await emit(BASE,{id:job.id,type:'done',text:'next-ok',finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}}) })() } } }) })
    await sleep(200)
    const r2 = await completion(BASE,'two')
    await sleep(300)
    const h = await health(BASE)
    check('stream active disconnect: pending kept until terminal', hMid.active !== null && hMid.pending === 1, JSON.stringify(hMid))
    check('stream active disconnect: late terminal frees slot', hAfter.queued===0 && hAfter.pending===0 && hAfter.active===null, JSON.stringify(hAfter))
    check('stream active disconnect: next request works', r2.status===200 && r2.body?.choices?.[0]?.message?.content==='next-ok', `status=${r2.status} body=${JSON.stringify(r2.body?.choices?.[0]?.message?.content)}`)
    check('stream active disconnect: drains', h.queued===0 && h.pending===0 && h.active===null, JSON.stringify(h))
    try{req?.destroy()}catch{}; try{req2?.destroy()}catch{}
  } finally { srv.kill() }
}

// 8) Streaming active disconnect + reconnect before terminal: no double-dispatch.
{
  const { srv, BASE } = startServer(8887)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'agent-server')
    const seen = []; let buf=''; let req=null
    const attach = () => {
      req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => { res.on('data',(c)=>{ buf+=c.toString(); let i; while((i=buf.indexOf('\n\n'))>=0){ const frame=buf.slice(0,i); buf=buf.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; seen.push(job.id) } } }) })
    }
    attach()
    await sleep(300)
    const ac = new AbortController()
    const p1 = post(BASE,'/v1/chat/completions',{messages:[{role:'user',content:'one'}],stream:true},{signal:ac.signal}).catch(e=>({aborted:e.name||String(e)}))
    await until(async()=>seen.length>=1,3000,'A dispatched')
    await sleep(100)
    ac.abort(); await sleep(150)
    // Reconnect before late terminal — server must re-dispatch same A (pending kept), not next job.
    try{req?.destroy()}catch{}; buf=''; await sleep(100); attach()
    await sleep(400)
    const seenAfterReconnect = seen.slice()
    // now send late terminal for A
    await emit(BASE,{id:seen[0],type:'done',text:'late-a',finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}})
    await sleep(400)
    const h = await health(BASE)
    // Only A should have been dispatched (possibly replayed once) — no B.
    const unique = [...new Set(seenAfterReconnect)]
    check('reconnect before terminal: no new job dispatched (only A replayed)', unique.length===1 && unique[0]===seen[0], `seen=${JSON.stringify(seenAfterReconnect.map(x=>x.slice(0,4)))}`)
    check('reconnect before terminal: queue drains after late terminal', h.queued===0 && h.pending===0 && h.active===null, JSON.stringify(h))
    try{req?.destroy()}catch{}
  } finally { srv.kill() }
}

console.log(failed ? `\n${failed} FAILURES` : '\nall checks passed')
process.exit(failed ? 1 : 0)
