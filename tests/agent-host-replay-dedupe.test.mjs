#!/usr/bin/env node
// AGENT-HOST-REPLAY-DEDUPE-TEST — a replayed SSE frame delivered after completion
// must not regenerate the same job.
//
//   node tests/agent-host-replay-dedupe.test.mjs
//
// No browser/GPU/weights. Real agent-server.mjs; fake host mirrors agent-host.ts.

import { spawn } from 'node:child_process'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import http from 'node:http'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
let failed = 0
const check = (name, ok, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(60)} ${detail}`); if (!ok) failed++ }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
async function until(fn, ms, what) { const t0=Date.now(); for(;;){ try{ if(await fn()) return }catch{} if(Date.now()-t0>ms) throw new Error(`timeout ${what}`); await sleep(50) } }
function post(BASE, path, body) { return fetch(`${BASE}${path}`, {method:'POST', headers:{'content-type':'application/json'}, body:JSON.stringify(body)}) }
const emit = (BASE, msg) => post(BASE, '/agent/emit', msg).then(r=>r.ok).catch(()=>false)
const completion = (BASE, text) => post(BASE, '/v1/chat/completions', {messages:[{role:'user',content:text}]}).then(async r=>({status:r.status, body:await r.json()}))
const health = async (BASE) => (await fetch(`${BASE}/health`)).json()
function startServer(port) { const srv = spawn('node', [resolve(ROOT,'scripts/agent-server.mjs')], { env:{...process.env,PORT:String(port)}, stdio:['ignore','ignore','inherit'] }); return { srv, BASE:`http://127.0.0.1:${port}` } }

// Fake host mirrors agent-host.ts. When recentDedupe=false it reproduces old
// behavior (dedupe only active/queued). When true it also remembers recent done ids.
function fakeHost(BASE, {genMs=500, recentDedupe}) {
  let busy=false, activeJobId=null; const localQueue=[]; const recentDone=new Set(); const RECENT=64
  const started=[]; const seen=[]; let buf=''; let req=null; let paused=[]; let hold=false
  const run = (job) => {
    if (activeJobId === job.id || localQueue.some(j=>j.id===job.id) || (recentDedupe && recentDone.has(job.id))) return
    if (busy) { localQueue.push(job); return }
    busy=true; activeJobId=job.id; started.push(job.id)
    void (async () => {
      let delivered = false
      try {
        await sleep(genMs)
        delivered = await emit(BASE,{id:job.id,type:'done',text:`answer-${started.length}`,finishReason:'stop',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}})
      } finally {
        if (delivered) { recentDone.add(job.id); if (recentDone.size>RECENT) recentDone.delete(recentDone.values().next().value) }
        busy=false; activeJobId=null; const next=localQueue.shift(); if(next) run(next)
      }
    })()
  }
  const deliver = (job) => { seen.push(job.id); run(job) }
  const attach = () => {
    req = http.get(`${BASE}/agent/jobs?model=queue-test`, (res) => {
      res.on('data', (c) => { buf+=c.toString(); let i; while((i=buf.indexOf('\n\n'))>=0){ const frame=buf.slice(0,i); buf=buf.slice(i+2); for(const line of frame.split('\n')){ if(!line.startsWith('data: ')) continue; let job; try{job=JSON.parse(line.slice(6))}catch{continue} if(!job?.id) continue; if(hold) paused.push(job); else deliver(job) } } })
    })
  }
  attach()
  return {
    close:()=>{try{req?.destroy()}catch{}},
    reconnectHold: async ()=>{ hold=true; try{req?.destroy()}catch{}; buf=''; await sleep(100); attach(); await sleep(300) },
    releaseHeld: ()=>{ hold=false; const p=paused.splice(0); for(const j of p) deliver(j) },
    get started(){return started}, get seen(){return seen}, get pausedCount(){return paused.length},
  }
}

// RED baseline: old dedupe (active/queued only) duplicates when replay arrives after completion.
{
  const {srv, BASE} = startServer(8885)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'server')
    const host = fakeHost(BASE, {genMs:800, recentDedupe:false})
    await sleep(300)
    const p1 = completion(BASE,'one')
    await until(()=>host.seen.length>=1, 3000, 'A dispatched')
    const firstId = host.seen[0]
    await host.reconnectHold()           // replay frame held while A still running
    const r1 = await p1                   // A completes; host clears activeJobId
    await sleep(300)
    host.releaseHeld()                    // delayed replay arrives after completion
    await sleep(1200)
    const dupes = host.started.filter(id=>id===firstId).length
    check('RED: delayed replay after completion regenerates same job (baseline)', dupes === 2, `startedCountForA=${dupes} started=${JSON.stringify(host.started.map(x=>x.slice(0,4)))}`)
    check('RED: original request still completed', r1.status===200, `status=${r1.status}`)
    host.close()
  } finally { srv.kill() }
}

// GREEN: recent-id dedupe prevents duplicate generation.
{
  const {srv, BASE} = startServer(8884)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'server')
    const host = fakeHost(BASE, {genMs:800, recentDedupe:true})
    await sleep(300)
    const p1 = completion(BASE,'one')
    await until(()=>host.seen.length>=1, 3000, 'A dispatched')
    const firstId = host.seen[0]
    await host.reconnectHold()
    const r1 = await p1
    await sleep(300)
    host.releaseHeld()
    await sleep(700)
    const dupes = host.started.filter(id=>id===firstId).length
    check('GREEN: delayed replay after completion does NOT regenerate', dupes === 1, `startedCountForA=${dupes} started=${JSON.stringify(host.started.map(x=>x.slice(0,4)))}`)
    check('GREEN: original request completed', r1.status===200, `status=${r1.status}`)
    host.close()
  } finally { srv.kill() }
}

// Control: normal distinct IDs still run; active/queued dedupe still works.
{
  const {srv, BASE} = startServer(8883)
  try {
    await until(async () => (await fetch(`${BASE}/health`)).ok, 15000, 'server')
    const host = fakeHost(BASE, {genMs:30, recentDedupe:true})
    await sleep(300)
    const p1 = completion(BASE,'one')
    const p2 = completion(BASE,'two')
    const r = await Promise.all([p1,p2])
    await sleep(500)
    const h = await health(BASE)
    check('control: two distinct requests both run', host.started.length===2 && new Set(host.started).size===2, `started=${host.started.length} unique=${new Set(host.started).size}`)
    check('control: both complete 200', r.every(x=>x.status===200), `statuses=${r.map(x=>x.status)}`)
    check('control: queue drains', h.queued===0 && h.pending===0 && h.active===null, JSON.stringify(h))
    host.close()
  } finally { srv.kill() }
}

console.log(failed ? `\n${failed} FAILURES` : '\nreplay-after-completion deduped (best-effort)')
process.exit(failed ? 1 : 0)
