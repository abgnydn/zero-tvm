#!/usr/bin/env node
// AGENT-SERVER — an OpenAI-shaped front door for the model running in a browser tab.
//
//   npm run dev                                    # terminal 1 (vite, :5173)
//   node scripts/agent-server.mjs                  # terminal 2 (this, :8017)
//   open http://localhost:5173/agent-host.html?model=qwen35
//
// Then point any OpenAI-compatible client at http://127.0.0.1:8017/v1 :
//
//   pi     ~/.pi/agent/models.json → provider baseUrl, api "openai-completions"
//   Cline  VS Code → API Provider "OpenAI Compatible" → Base URL + model id
//
// WHY THIS SHAPE. The engine only runs in a browser — engine-core imports
// weight-loader, which reads GPUBufferUsage at module scope, and the weights
// live in OPFS. So the model cannot move to the server; the server has to come
// to the model. share.ts already proves the pattern (a tab that hosts the model
// and answers remote requests over WebRTC); this is the same idea with an HTTP
// front door instead of a room link.
//
// TRANSPORT: SSE down, POST up. No WebSocket library — `ws` is only in this
// tree transitively via puppeteer and would vanish on a dependency bump. SSE is
// also exactly what the OpenAI streaming API speaks, so both halves of this
// file use one mechanism.
//
//   browser  GET  /agent/jobs   → an SSE stream of work
//   browser  POST /agent/emit   → token batches and the final result
//   client   POST /v1/chat/completions
//   client   GET  /v1/models
//
// LOCALHOST ONLY, and deliberately: it binds 127.0.0.1 and has no auth. It
// hands whatever a client sends straight to a model in a tab.

import { createServer } from 'node:http'
import { randomUUID } from 'node:crypto'

const PORT = Number(process.env.PORT) || 8017
const VERBOSE = process.argv.includes('--verbose')

/** Jobs handed to the browser but not yet finished, by id. */
const pending = new Map()
/** The browser's SSE connection, or null when no tab is hosting. */
let host = null
let hostModel = null

const log = (...a) => console.log(`[agent-server]`, ...a)
const vlog = (...a) => { if (VERBOSE) console.log(`[agent-server]`, ...a) }

const json = (res, code, body) => {
  const s = JSON.stringify(body)
  res.writeHead(code, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(s) })
  res.end(s)
}

/** OpenAI's error envelope. A bare string here makes clients report a parse
 *  failure instead of the actual problem, which is a miserable thing to debug
 *  from inside an editor extension. */
const fail = (res, code, message, type = 'invalid_request_error') =>
  json(res, code, { error: { message, type, param: null, code: null } })

const readBody = (req) => new Promise((resolve, reject) => {
  const chunks = []
  req.on('data', (c) => chunks.push(c))
  req.on('end', () => {
    try { resolve(JSON.parse(Buffer.concat(chunks).toString() || '{}')) }
    catch (e) { reject(e) }
  })
  req.on('error', reject)
})

/**
 * Content can be a string OR an array of parts — every modern client sends the
 * array form at least sometimes (image blocks, cache_control markers), and a
 * shim that assumes strings silently renders "[object Object]" into the prompt.
 * Non-text parts are dropped with a note rather than crashing: this engine has
 * no vision tower wired, so an image cannot be honoured, and failing the whole
 * request over one is worse than answering without it.
 */
function flattenContent(content) {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  const out = []
  for (const part of content) {
    if (typeof part === 'string') out.push(part)
    else if (part?.type === 'text') out.push(part.text ?? '')
    else if (part?.type === 'image_url' || part?.type === 'image') out.push('[image omitted: no vision tower]')
  }
  return out.join('')
}

/**
 * OpenAI roles → what the chat templates understand.
 * `developer` is the newer spelling of `system` and clients do send it.
 *
 * `tool` is passed through UNCHANGED. It used to be folded to `user` right
 * here, which reads as harmless — a tool response does render in a user turn —
 * but the content also has to be wrapped in the template's <tool_response>
 * markers, and that needs the dialect, which only the tab knows. Folding early
 * destroyed the role and the wrapping never happened. agent-host.ts calls
 * foldToolResults once it has the dialect.
 */
function normalizeMessages(messages) {
  const out = []
  for (const m of messages ?? []) {
    const role = m.role === 'developer' ? 'system' : m.role
    if (role !== 'system' && role !== 'user' && role !== 'assistant' && role !== 'tool') continue
    out.push({ role, content: flattenContent(m.content), toolCalls: m.tool_calls, toolCallId: m.tool_call_id })
  }
  return out
}

function dispatch(job) {
  if (!host) throw new Error('no browser tab is hosting a model')
  pending.set(job.id, job)
  host.write(`data: ${JSON.stringify(job.request)}\n\n`)
  vlog(`-> tab  job ${job.id.slice(0, 8)} (${job.request.messages.length} messages)`)
}

/** FIFO of jobs the tab has not seen yet. The engine has ONE KV cache — two
 *  concurrent generations interleave and corrupt each other silently (the
 *  entrance's engine-lock exists for the same reason) — so the server holds
 *  the HTTP connection open and serves one job at a time. A second request
 *  WAITS; it is not rejected (pi retries 5xx with backoff and hangs ~2 min,
 *  and a 4xx would lie — the request itself is fine). Jobs enter `pending`
 *  only on dispatch; everything waiting lives here.
 *
 *  Cancellation: a client that disconnects while queued is dropped without
 *  ever reaching the tab (`closed`, checked at dispatch). A client that
 *  disconnects mid-run still burns its GPU time — the tab cannot preempt a
 *  generation — but its result is discarded and the queue moves on. */
const queue = []
let activeId = null

function pumpQueue() {
  if (activeId !== null || !host) return
  while (queue.length) {
    const job = queue.shift()
    if (job.closed) continue
    activeId = job.id
    try {
      dispatch(job)
    } catch (e) {
      activeId = null
      job.onError(e)
    }
    return
  }
}

function finishJob(id) {
  if (activeId === id) { activeId = null; pumpQueue() }
}

function enqueue(job) {
  queue.push(job)
  pumpQueue()
}

// Origins allowed to reach this server. `*` was wrong, and binding 127.0.0.1
// does not save it: EventSource is a SIMPLE CORS GET, so any page the user has
// open could `new EventSource('http://127.0.0.1:8017/agent/jobs')`, EVICT the
// real host tab (the handler below ends the previous host on connect), and
// then receive every job — i.e. every prompt Claude Code or pi sends, file
// contents included. The threat is a page in the user's browser, not a remote
// socket, and same-origin policy does not cover a wildcard.
//
// Localhost origins only, any port: the dev server moves (5173, 4173, 8017)
// and pinning one would break `npm run dev`.
const LOCAL_ORIGIN = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/
function applyCors(req, res) {
  const origin = req.headers.origin
  // No Origin header is NOT proof of a native client: a no-cors GET — <img src>,
  // <script src>, fetch(mode:'no-cors') — omits it too. Such a request cannot
  // READ the response, but /agent/jobs EVICTS the current host on connect, so a
  // drive-by page could still knock the real tab off the server without ever
  // seeing a byte. Browsers always send Sec-Fetch-Site and a page cannot forge
  // it; a native client sends neither header, which is the case we allow.
  const site = req.headers['sec-fetch-site']
  if (origin === undefined) {
    if (site === undefined) return true          // curl / pi / a native client
    if (site === 'same-origin' || site === 'same-site' || site === 'none') return true
    res.writeHead(403, { 'content-type': 'text/plain' })
      .end(`cross-site request (sec-fetch-site: ${site}) is not allowed\n`)
    return false
  }
  if (!LOCAL_ORIGIN.test(origin)) {
    res.writeHead(403, { 'content-type': 'text/plain' })
      .end(`origin ${origin} is not allowed; this server serves localhost pages only\n`)
    return false
  }
  res.setHeader('access-control-allow-origin', origin)
  res.setHeader('vary', 'origin')
  res.setHeader('access-control-allow-headers', 'content-type, authorization')
  return true
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`)
  const path = url.pathname

  if (!applyCors(req, res)) return
  if (req.method === 'OPTIONS') { res.writeHead(204).end(); return }

  // ---- the browser host ---------------------------------------------------

  if (path === '/agent/jobs' && req.method === 'GET') {
    if (host) { host.end() }   // a reloaded tab replaces the old one
    hostModel = url.searchParams.get('model') || 'zero-tvm'
    res.writeHead(200, {
      'content-type': 'text/event-stream',
      'cache-control': 'no-cache',
      connection: 'keep-alive',
    })
    res.write(': connected\n\n')
    host = res
    log(`tab connected, hosting "${hostModel}"`)
    // The one in-flight job, if it survived in `pending`, goes back to the
    // tab — a disconnect mid-generation killed that run, and the engine
    // replays from the prompt. Anything merely queued was never dispatched
    // and waits its turn via pumpQueue; re-sending the whole map the old
    // way handed the tab N jobs at once, which is the interleave this
    // queue exists to prevent.
    const failedTerminal = url.searchParams.get('failedTerminal')
    if (failedTerminal !== null && failedTerminal === activeId) {
      // The tab already finished generation, but could not confirm delivery.
      // Fail only that job. If its POST actually arrived, activeId is already
      // different and normal reconnect/dedupe handles the next job.
      const failedJob = pending.get(failedTerminal)
      pending.delete(failedTerminal)
      log(`terminal delivery failed for job ${failedTerminal.slice(0, 8)}; releasing slot`)
      failedJob?.onError(new Error('terminal delivery failed in the browser host; retry the request'))
      finishJob(failedTerminal)
    } else if (activeId !== null && pending.has(activeId)) {
      try { dispatch(pending.get(activeId)) } catch (e) { log('re-dispatch failed:', e.message) }
    } else {
      activeId = null
      pumpQueue()
    }
    req.on('close', () => {
      if (host === res) { host = null; log('tab disconnected') }
    })
    return
  }

  if (path === '/agent/emit' && req.method === 'POST') {
    let msg
    try { msg = await readBody(req) } catch { return fail(res, 400, 'bad JSON') }
    const job = pending.get(msg.id)
    // A cancelled-while-active stream deleted its pending entry on disconnect;
    // its late terminal still frees the tab for the queue. Delta must NOT free
    // the slot — doing so dispatches the next job while the current one is still
    // generating (the interleave this queue exists to prevent).
    const terminal = msg.type === 'done' || msg.type === 'error'
    if (terminal) finishJob(msg.id)
    if (!job) { json(res, 200, { ok: true, unknown: true }); return }
    let emitResponse = { ok: true }
    try {
      if (msg.type === 'delta') { job.deltaCount++; job.onDelta(msg.text) }
      else if (msg.type === 'done') {
        pending.delete(msg.id)
        finishJob(msg.id)
        // A STREAM's content is its deltas only (a nonstream reply carries its
        // text in the terminal), so when the host reports more attempted deltas
        // than arrived, fail loudly instead of completing a reply whose text
        // never got here. The host counts attempts, not acknowledgements: a
        // lost response after delivery still matches, a never-sent delta does
        // not. Old hosts omit hostDeltas and keep the previous behaviour.
        if (job.isStream && typeof msg.hostDeltas === 'number' && msg.hostDeltas !== job.deltaCount) {
          log(`incomplete stream for job ${msg.id.slice(0, 8)}: host attempted ${msg.hostDeltas} deltas, server received ${job.deltaCount}`)
          job.onError(new Error(
            `incomplete stream: the host attempted ${msg.hostDeltas} text batch(es) but this server received ${job.deltaCount}; the reply was cut short — retry the request`))
          emitResponse = { ok: true, incomplete: true, expected: msg.hostDeltas, received: job.deltaCount }
        } else {
          job.onDone(msg)
        }
      }
      else if (msg.type === 'error') { pending.delete(msg.id); finishJob(msg.id); job.onError(new Error(msg.message)) }
    } catch (e) { log('emit handler threw:', e.message) }
    json(res, 200, emitResponse)
    return
  }

  // ---- the OpenAI surface -------------------------------------------------

  if (path === '/v1/models' && req.method === 'GET') {
    // Neither client NEEDS this: pi takes its model list entirely from
    // ~/.pi/agent/models.json and never asks, and Cline only calls it to fill
    // the settings dropdown, falling back to a free-text box on any error.
    // Kept because it costs nothing and makes the dropdown work — and it
    // answers even with no tab connected, so "is the server up" is separable
    // from "is a model loaded".
    json(res, 200, {
      object: 'list',
      data: [{
        id: hostModel ?? 'zero-tvm',
        object: 'model',
        created: 0,
        owned_by: 'zero-tvm',
      }],
    })
    return
  }

  if (path === '/v1/chat/completions' && req.method === 'POST') {
    let body
    try { body = await readBody(req) } catch { return fail(res, 400, 'bad JSON') }
    if (!host) {
      // 400, NOT 503. pi retries 5xx with backoff — a 503 here makes it hang
      // for ~2 minutes and then fail, instead of telling you to open the tab.
      // Verified against pi 0.84.1's own retry path. The same reasoning applies
      // to every unrecoverable condition below: prefer 4xx.
      return fail(res, 400,
        'no browser tab is hosting a model — open agent-host.html and wait for "hosting"')
    }
    const messages = normalizeMessages(body.messages)
    if (!messages.length) return fail(res, 400, 'messages must contain at least one entry')
    // THE LM STUDIO TRAP, closed: their server answers with whatever model is
    // resident no matter what `model` the request names — requests for
    // nonexistent ids got HTTP 200 from the wrong model. Here a named model
    // that is not the hosted one is a hard 400 that says how to switch.
    if (body.model && hostModel
        && body.model !== hostModel && body.model !== 'ztvm' && body.model !== 'zero-tvm') {
      return fail(res, 400,
        `this tab hosts "${hostModel}", the request asked for "${body.model}" — `
        + `relaunch with: npm run agent -- <model>`)
    }

    const id = randomUUID()
    const created = Math.floor(Date.now() / 1000)
    const model = body.model || hostModel || 'zero-tvm'
    const stream = body.stream === true

    const request = {
      id,
      messages,
      tools: body.tools ?? null,
      maxTokens: body.max_tokens ?? body.max_completion_tokens ?? null,
      temperature: body.temperature ?? null,
      topP: body.top_p ?? null,
      stop: typeof body.stop === 'string' ? [body.stop] : (body.stop ?? null),
    }

    if (!stream) {
      let text = ''
      let closed = false
      const job = { id, request, closed: false, onDelta: null, onDone: null, onError: null, deltaCount: 0 }
      // `res`, not `req`: for a held response (body consumed, nothing written
      // yet) req-close never fires on this Node — only the socket does. res
      // fires on premature close in both cases; writableEnded tells the normal
      // end (which also closes) apart from a client that went away.
      res.on('close', () => {
        if (res.writableEnded) return
        closed = true
        job.closed = true
        const i = queue.indexOf(job)
        if (i >= 0) {
          queue.splice(i, 1)
          // queued (never dispatched): reject so the handler exits; no slot held.
          job.onError?.(new Error('client disconnected'))
        }
        // active: let the host's late terminal free the slot and settle.
      })
      try {
        const done = await new Promise((resolve, reject) => {
          job.onDelta = (t) => { text += t }
          job.onDone = resolve
          job.onError = reject
          enqueue(job)
        })
        if (closed) return
        json(res, 200, {
          id: `chatcmpl-${id}`, object: 'chat.completion', created, model,
          choices: [{
            index: 0,
            message: {
              role: 'assistant',
              content: done.text ?? text,
              ...(done.toolCalls?.length ? { tool_calls: done.toolCalls } : {}),
            },
            finish_reason: done.finishReason ?? 'stop',
          }],
          usage: done.usage ?? { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        })
      } catch (e) {
        pending.delete(id)
        if (closed) return
        // 4xx for the same reason: these are context overflow, a busy tab, or a
        // dead tab — none of them get better by retrying.
        fail(res, 400, e.message)
      }
      return
    }

    res.writeHead(200, {
      'content-type': 'text/event-stream',
      'cache-control': 'no-cache',
      connection: 'keep-alive',
    })
    const send = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`)
    const chunk = (delta, finish = null) => send({
      id: `chatcmpl-${id}`, object: 'chat.completion.chunk', created, model,
      choices: [{ index: 0, delta, finish_reason: finish }],
    })

    // The FIRST chunk carries role and no content. Clients key off it to open
    // the assistant message; several render nothing at all without it.
    chunk({ role: 'assistant', content: '' })

    let closed = false
    try {
      const done = await new Promise((resolve, reject) => {
        const job = {
          id, request, closed: false,
          deltaCount: 0, isStream: true,
          onDelta: (t) => { if (!closed) chunk({ content: t }) },
          onDone: resolve, onError: reject,
        }
        // res-close, not req-close — see the non-streaming path: a held response
        // never delivers req-close on this Node.
        res.on('close', () => {
          if (res.writableEnded) return
          closed = true
          const qi = queue.findIndex((j) => j.id === id)
          if (qi >= 0) {
            queue.splice(qi, 1)
            pending.delete(id)
            // queued (never dispatched): reject so the handler exits; no slot held.
            job.onError(new Error('client disconnected'))
            return
          }
          // active: keep pending so reconnect re-dispatches the same job and a late
          // terminal can still settle the handler/slot. Do not free activeId here.
        })
        enqueue(job)
      })
      if (!closed) {
        if (done.toolCalls?.length) {
          chunk({ tool_calls: done.toolCalls.map((c, i) => ({ index: i, ...c })) })
        }
        chunk({}, done.finishReason ?? 'stop')
        if (body.stream_options?.include_usage) {
          send({
            id: `chatcmpl-${id}`, object: 'chat.completion.chunk', created, model,
            choices: [], usage: done.usage ?? { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
          })
        }
        res.write('data: [DONE]\n\n')
        res.end()
      }
    } catch (e) {
      pending.delete(id)
      if (!closed) {
        // Mid-stream there is no status code left to set, so the error has to
        // ride the stream. Clients differ on what they surface; both a chunk
        // and an error frame are sent so neither shows a silent empty reply.
        try {
          send({ error: { message: e.message, type: 'server_error' } })
          chunk({ content: `\n\n[zero-tvm error: ${e.message}]` }, 'stop')
          res.write('data: [DONE]\n\n')
          res.end()
        } catch { /* client already gone */ }
      }
    }
    return
  }

  if (path === '/' || path === '/health') {
    json(res, 200, { ok: true, hosting: hostModel, tabConnected: !!host, pending: pending.size, queued: queue.length, active: activeId?.slice(0, 8) ?? null })
    return
  }

  fail(res, 404, `no route ${req.method} ${path}`)
})

server.listen(PORT, '127.0.0.1', () => {
  log(`listening on http://127.0.0.1:${PORT}`)
  log(`  OpenAI base URL:  http://127.0.0.1:${PORT}/v1`)
  log(`  waiting for a tab: http://localhost:5173/agent-host.html?model=qwen35`)
})
