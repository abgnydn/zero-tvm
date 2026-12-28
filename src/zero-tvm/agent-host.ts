/**
 * AGENT-HOST — this tab hosts a model and answers OpenAI-shaped requests
 * relayed by scripts/agent-server.mjs.
 *
 *   npm run dev
 *   node scripts/agent-server.mjs
 *   open http://localhost:5173/agent-host.html?model=qwen35
 *
 * Then any OpenAI-compatible client (pi, Cline, curl) points at
 * http://127.0.0.1:8017/v1 and talks to a model running on WebGPU in a tab.
 *
 * WHY A TAB. The engine only runs in a browser — engine-core imports
 * weight-loader, which reads GPUBufferUsage at module scope, and the weights
 * live in OPFS. The model cannot move to the server, so the server comes to
 * the model. share.ts already does this over WebRTC for another human; this
 * does it over localhost HTTP for a program.
 *
 * TRANSPORT. EventSource down for jobs, fetch POST up for token batches. No
 * WebSocket: `ws` is only in this tree transitively via puppeteer.
 *
 * THE THING THAT WILL BITE. Chrome throttles a BACKGROUNDED tab hard — share.ts
 * measured ~23 tok/s against ~65 in a focused tab. An agent run is long and
 * unattended, which is exactly when the tab is not focused. Keep it visible, or
 * keep the window frontmost on a second display.
 */

import { bootEngine } from './loading-ui.js'
import { buildDecodeEngine, allocKVFor } from './engine-core.js'
import { parseVariantFlags, ENGINE_GPU_FEATURES, type VariantFlags } from './variants.js'
import { autoBranchFlagFromSearch } from './auto-branch.js'
import { poolSave, poolTryRestore, poolConfigFor, type PoolConfig } from './kv-pool.js'
import { specFromSearch, buildChatPromptFor, modelBranding } from './model-select.js'
import { HostJobQueue } from './agent-host-queue.js'
import { Emitter, agentJobsUrl } from './agent-host-emitter.js'
import { createStopFilter } from './stop-sequence.js'
import { createTokenStreamDecoder } from './token-stream.js'
import {
  withTools, parseToolCalls, renderAssistantCalls, foldToolResults, toolDialectFor,
  type ToolDef, type ToolChatMessage,
} from './tool-calls.js'

/** One unit of work as scripts/agent-server.mjs relays it. */
interface Job {
  id: string
  messages: {
    role: 'system' | 'user' | 'assistant'
    content: string
    /** OpenAI `tool_calls` off an assistant turn, relayed verbatim. */
    toolCalls?: { id?: string; type?: string; function?: { name?: string; arguments?: string } }[]
  }[]
  tools: ToolDef[] | null
  maxTokens: number | null
  temperature: number | null
  topP: number | null
  stop: string[] | null
}

/** `?server=` is operator convenience for a non-default port, NOT a way to
 *  point this page at an arbitrary host. agent-host.html is a production build
 *  input and public/_headers sets no CSP, so an unvalidated value here means a
 *  link can aim the page — and the consent dialog still says "127.0.0.1:8017"
 *  while it does. Localhost only; anything else falls back to the default. */
const LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/
const DEFAULT_SERVER = 'http://127.0.0.1:8017'
const SERVER = ((): string => {
  const raw = new URL(location.href).searchParams.get('server')
  if (!raw) return DEFAULT_SERVER
  try {
    const u = new URL(raw)
    // Scheme AND host. `javascript://localhost/x` and `ftp://localhost/x` both
    // pass a hostname-only check — the first yields origin "null".
    if ((u.protocol === 'http:' || u.protocol === 'https:') && LOCAL_HOST.test(u.hostname)) return u.origin
    console.warn(`[agent-host] ignoring ?server=${raw} — not a localhost origin`)
  } catch {
    console.warn(`[agent-host] ignoring ?server=${raw} — not a URL`)
  }
  return DEFAULT_SERVER
})()

const el = (id: string) => document.getElementById(id)!
const setStatus = (t: string, cls = '') => { const s = el('status'); s.textContent = t; s.className = cls }
const logLine = (t: string) => {
  const p = el('log')
  p.textContent = `${new Date().toLocaleTimeString()}  ${t}\n${p.textContent}`.split('\n').slice(0, 200).join('\n')
}

const spec = specFromSearch(location.search)
const brand = modelBranding(spec)
el('model').textContent = `${brand.name} — ${brand.params}`

/** Which tool convention this spec's template speaks.
 *
 *  ChatML does NOT determine this — the Qwen line ships both call formats
 *  under it, so every entry here is read off that checkpoint's own
 *  chat_template.jinja and pinned in tool-calls.ts against the vendor text:
 *
 *    chatml-xml   Qwen3.5-4B, Qwen3.5-9B, Qwen3.6-35B-A3B, Qwen3.8-27B — the
 *                 template spells out
 *                 `<tool_call><function=NAME><parameter=K>V</parameter>…`
 *    chatml-json  Qwen3-4B, Qwen3-30B-A3B — a JSON object inside <tool_call>
 *
 *  Qwen3.5 was listed on the json line here until 2026-08-19 and it is not: its
 *  template ships the XML form, moves the tools block ahead of the system text,
 *  and changes the past-turn <think> rule, all three together. That is why the
 *  dialect is now derived from the chat template id rather than from a set of
 *  name prefixes — the prefix set caught Qwen3.8 only after it shipped wrong,
 *  and still missed both 3.5 builds.
 *
 *  A model whose template was never read must NOT be guessed at: the wrong
 *  dialect renders tool blocks the model cannot follow and parses calls it
 *  never made, which reads as "the model is bad at tools" rather than as a
 *  wiring bug.
 */
// No top-level await: the build targets es2020 (vite.config.ts), where it is a
// hard error. Everything below the boot lives inside main(), started at the
// bottom of the file — the same shape chat.ts uses.
/**
 * Consent gate. This page had NO button of any kind — `querySelectorAll(
 * 'button')` returned an empty list — and called bootEngine on load, so simply
 * opening it started the weight download. Measured during review: 19 MB off the
 * HF CDN in 12 seconds with nothing pressed, on the way to ~1.8 GB.
 *
 * It is worse here than anywhere else, because this page ALSO cannot work
 * without a local agent-server on 127.0.0.1:8017 — so the bandwidth bought a
 * page that then sits on "booting…" forever. And the manifest the aborted
 * download leaves in OPFS used to disarm the chat page's gate (see
 * cache-probe.ts).
 */
async function confirmBoot(): Promise<void> {
  const { isModelCached } = await import('./cache-probe.js')
  if (await isModelCached(spec)) return
  const dlg = document.createElement('dialog')
  dlg.id = 'agent-gate'
  dlg.style.cssText = 'width:calc(100vw - 2rem);max-width:32rem;background:#0f1216;color:#d6dbe1;border:1px solid #21262d;'
    + 'border-radius:10px;padding:1.5rem 1.6rem;font:inherit'
  dlg.innerHTML = `
    <h2 style="font-size:1rem;margin:0 0 .7rem">Run ${spec.id} in this tab?</h2>
    <p style="color:#8b949e;margin:0 0 .7rem">
      This is a developer surface. It downloads the model
      and then talks to an agent-server on <code>127.0.0.1:8017</code> —
      start it with <code>npm run agent</code> from the repo. Without that
      server running, this page has nothing to serve.
    </p>
    <p class="warn" style="margin:0 0 1.1rem">Weights download once and cache locally.</p>
    <div style="display:flex;gap:.8rem;justify-content:flex-end">
      <a href="/" style="color:#7d8590">Not now</a>
      <button type="button" id="agent-gate-go" autofocus
        style="background:#d29922;color:#0b0d10;border:0;border-radius:8px;padding:.55rem 1.1rem;
               font:inherit;font-weight:600;cursor:pointer">Download &amp; boot</button>
    </div>`
  document.body.appendChild(dlg)
  dlg.showModal()
  await new Promise<void>((resolve) => {
    dlg.querySelector<HTMLButtonElement>('#agent-gate-go')?.addEventListener('click', () => {
      dlg.close(); dlg.remove(); resolve()
    }, { once: true })
  })
}

async function main(): Promise<void> {
  let flags: VariantFlags | null = null
  // Same reason as share.ts: say it BEFORE the consent dialog offers a
  // download the engine could never use.
  if (!('gpu' in navigator)) {
    setStatus('cannot boot: this browser has no WebGPU — Chrome and Edge ship it', 'err')
    return
  }
  await confirmBoot()
  const boot = await bootEngine({
    spec,
    optionalFeatures: ENGINE_GPU_FEATURES,
    probeSubgroups: true,
    // The default boot is the SCALAR composition — no subgroups, no chunked
    // prefill. This surface exists for agents, where prefill dominates, so it
    // builds the chat-class engine the same way chat.ts does (and remembers
    // the flags: the KV pool fingerprints them).
    buildEngine: async ({ device, weights, sgSizeOk, spec: sp }) => {
      flags = parseVariantFlags(location.search, {
        hasSubgroupsFeature: (device.features as ReadonlySet<string>).has('subgroups'),
        sgSizeOk,
      })
      // PAGING_PLAN §3.11: automatic branch retention/switching — a retried
      // or redirected agent turn keeps the overwritten prefix resident, and
      // revisiting it attaches pages by reference instead of re-prefilling.
      // Pure-attention engines only (the engine ignores it on hybrids/MLA/
      // stages). ?branch=0 opts out; gate: scripts/auto-branch-test.mjs.
      const autoBranch = autoBranchFlagFromSearch(location.search)
      return await buildDecodeEngine(device, weights, allocKVFor(device, sp, flags), {
        spec: sp, variants: flags, autoBranch,
      })
    },
  })
  if (!boot.ok) {
    setStatus(`cannot boot: ${boot.reason}`, 'err')
    throw new Error(boot.reason)
  }
  const { engine, tokenizer } = boot
  const dialect = toolDialectFor(spec.chatTemplateId)

  // KV POOL (paging Phase 1): a saved prefix survives reload/crash/restart and
  // restores in ~0.4s where re-prefill costs the whole prompt. ?pool=0 opts
  // out. The gate behind this is scripts/kv-pool-test.mjs — cold restore is
  // token-identical to full prefill under the per-token path, and shares the
  // existing cross-turn-reuse tolerance under chunking.
  const poolOn = new URL(location.href).searchParams.get('pool') !== '0'
  // Same inputs that built the engine: int8KV comes from resolveInt8Mode on
  // the live flags (default ?kv8 ON), never a hardcoded false.
  const poolCfg = (): PoolConfig => poolConfigFor(spec, flags!, {
    fused: false,
    adapter: { vendor: 'browser', architecture: 'webgpu' },
  })
  let poolTried = false
  // Save on IDLE, not per-job: exportKV's readback takes ~100-300ms, and doing
  // it between `done` and `busy=false` made every back-to-back request bounce
  // off "busy" (the agent-server test caught it — a pipelined client saw its
  // second request refused). A snapshot 1.5s after the last job is the same
  // durability for a restart, and a new job cancels the pending save. `saving`
  // serializes the one real hazard: a readback overlapping the next
  // generation's writes would tear the snapshot.
  let saveTimer: number | null = null
  let saving: Promise<void> | null = null
  const scheduleSave = () => {
    if (!poolOn) return
    if (saveTimer !== null) clearTimeout(saveTimer)
    saveTimer = self.setTimeout(() => {
      saveTimer = null
      if (jobQueue.busy) return          // a job started; it will reschedule when done
      saving = (async () => {
        try {
          const sv = await poolSave(engine, poolCfg())
          if (sv.tokens) logLine(`pool: saved ${sv.tokens} tokens`)
        } catch (e2) { logLine(`pool: save failed (${(e2 as Error).message})`) }
      })().finally(() => { saving = null })
    }, 1500)
  }
  setStatus(`ready — ${spec.maxContext.toLocaleString()} token context, ${dialect}`, 'ok')
  logLine(`engine up: ${spec.id}, dialect ${dialect}`)

const send = (body: string, signal?: AbortSignal) => fetch(`${SERVER}/agent/emit`, {
  method: 'POST',
  headers: { 'content-type': 'application/json' },
  body,
  signal,
})

const jobQueue = new HostJobQueue<Job>(64)
let eventSource: EventSource | undefined

async function run(job: Job): Promise<void> {
  // ONE AT A TIME. There is a single engine with a single KV cache; two
  // concurrent generations would interleave into each other's cache and return
  // fluent nonsense. The server serializes jobs, but its next SSE dispatch can
  // arrive while this tab is still awaiting the previous done POST (busy not
  // cleared yet) — queue locally instead of rejecting a legitimately serialized
  // job as "busy". Reconnect can replay an active/queued job: dedupe by id.
  // A replayed frame can also arrive AFTER completion (done POST in flight);
  // remember recent ids to avoid duplicate generation (best-effort, bounded).
  // Queue/dedupe logic lives in agent-host-queue.ts (source-backed tests).
  const decision = jobQueue.accept(job)
  if (decision === 'drop' || decision === 'queued') return
  if (saveTimer !== null) { clearTimeout(saveTimer); saveTimer = null }
  const t0 = performance.now()
  const emit = new Emitter(job.id, send, logLine)
  let terminalDelivered = false
  try {
    if (saving) await saving          // never generate over a readback
    // An assistant turn that called a tool arrives as
    // {content: null, tool_calls: [...]} — flattening it to '' would erase the
    // call from the transcript, and from turn 2 onward the model would not see
    // what it had already done. Render it back in this dialect's own syntax,
    // which is the same text the model emitted in the first place.
    let messages: ToolChatMessage[] = foldToolResults(dialect, job.messages.map((m) => {
      if (m.role !== 'assistant' || !m.toolCalls?.length) return { role: m.role, content: m.content }
      const calls = m.toolCalls.map((c) => {
        let args: Record<string, unknown> = {}
        try { args = JSON.parse(c.function?.arguments || '{}') } catch { /* keep {} */ }
        return { name: c.function?.name ?? '', arguments: args }
      })
      return { role: m.role, content: renderAssistantCalls(dialect, m.content ?? '', calls) }
    }))
    if (job.tools?.length) messages = withTools(dialect, messages, job.tools)

    const split = { genStart: 0 }
    const promptIds = buildChatPromptFor(
      spec, messages as Parameters<typeof buildChatPromptFor>[1], tokenizer, split)
    if (poolOn && !poolTried) {
      // Once, on the first request after boot — a reload is the case the pool
      // exists for. Later requests ride the in-session absorbed record.
      poolTried = true
      const r = await poolTryRestore(engine, poolCfg(), promptIds)
      logLine(r.restored ? `pool: restored ${r.restored} tokens` : `pool: miss (${r.reason})`)
    }
    if (promptIds.length >= spec.maxContext) {
      throw new Error(
        `prompt is ${promptIds.length} tokens, context is ${spec.maxContext}. `
        + `Lower the client's context window, or use a spec with a bigger one `
        + `(qwen35 and llama32 are 32,768).`)
    }

    // Leave room to answer. A client's max_tokens is a ceiling, not a promise —
    // asking for 8k out of a 32k window with a 30k prompt cannot be honoured.
    const room = spec.maxContext - promptIds.length
    const budget = Math.max(1, Math.min(job.maxTokens ?? room, room))

    engine.setSampling(
      job.temperature != null && job.temperature > 0
        ? { temperature: job.temperature, topP: job.topP ?? 1 }
        : null,
    )

    let out = ''
    const stop = createStopFilter(job.stop ?? [])
    // Decode the whole emitted prefix per token, not `decode([id])`: the SPM
    // decoder's one-space strip and multi-byte UTF-8 split across tokens both
    // break per-token decoding (token-stream.ts has the measurements).
    const stream = createTokenStreamDecoder(tokenizer)
    const ids = await engine.generatePipelined(promptIds, budget, (id) => {
      const piece = stream.push(id)
      out += piece
      // Client-supplied stop strings. The engine only knows the spec's stop
      // TOKENS, and a client that passes `stop` expects them honoured. Emit only
      // text provably before any stop sequence (a stop may span token chunks).
      const r = stop.push(piece)
      if (r.emit) emit.push(r.emit)
    }, () => stop.hit !== null, undefined, split.genStart)

    if (!stop.hit) {
      // Release anything the decoder held back as a possible partial
      // character (a real trailing U+FFFD) before flushing the stop filter.
      const held = stream.flush()
      if (held) {
        const r = stop.push(held)
        if (r.emit) emit.push(r.emit)
      }
    }
    if (!stop.hit) {
      const tail = stop.flush()
      if (tail) emit.push(tail)
    }
    await emit.flush()
    out = stop.visible

    // Tool calls are parsed from the COMPLETE output. Parsing incrementally
    // would risk announcing a call the model has not finished writing —
    // tool-calls.ts is explicit that a prefix must never claim a finished call.
    const parsed = job.tools?.length ? parseToolCalls(dialect, out) : { text: out, calls: [] }
    const toolCalls = parsed.calls.map((c, i) => ({
      id: `call_${job.id.slice(0, 8)}_${i}`,
      type: 'function' as const,
      function: { name: c.name, arguments: JSON.stringify(c.arguments ?? {}) },
    }))

    const secs = (performance.now() - t0) / 1000
    logLine(`${job.id.slice(0, 8)}  ${promptIds.length} in / ${ids.length} out`
      + `  ${(ids.length / secs).toFixed(1)} tok/s`
      + (toolCalls.length ? `  ${toolCalls.length} tool call(s)` : ''))

    terminalDelivered = await emit.post({
      type: 'done',
      text: parsed.text,
      toolCalls,
      finishReason: toolCalls.length ? 'tool_calls'
        : ids.length >= budget ? 'length' : 'stop',
      usage: {
        prompt_tokens: promptIds.length,
        completion_tokens: ids.length,
        total_tokens: promptIds.length + ids.length,
      },
    })
  } catch (e) {
    await emit.flush()
    logLine(`${job.id.slice(0, 8)}  ERROR ${(e as Error).message}`)
    terminalDelivered = await emit.post({ type: 'error', message: (e as Error).message })
  } finally {
    const next = jobQueue.finish(job.id, terminalDelivered)
    if (!terminalDelivered) {
      logLine(`${job.id.slice(0, 8)} terminal delivery failed — recovering the server slot`)
      setStatus('terminal delivery failed — reconnecting to recover', 'err')
      connect(job.id)
    }
    if (next) void run(next)
    else scheduleSave()
  }
}

function connect(failedTerminal?: string): void {
  eventSource?.close()
  const es = new EventSource(agentJobsUrl(SERVER, spec.id, failedTerminal))
  eventSource = es
  es.onopen = () => { setStatus(`hosting ${spec.id} → ${SERVER}/v1`, 'ok'); logLine('connected to agent-server') }
  es.onmessage = (ev) => {
    const job = JSON.parse(ev.data) as Job
    if (job.id === failedTerminal) {
      // Older servers ignore the recovery flag. Never regenerate in response
      // to this abandoned terminal; make the required operator action visible.
      es.close()
      setStatus('terminal recovery unsupported — update/restart agent-server and reload this tab', 'err')
      return
    }
    void run(job)
  }
  es.onerror = () => {
    // EventSource retries on its own; the status line is the only honest
    // signal that the server went away, since jobs simply stop arriving.
    setStatus(failedTerminal
      ? 'terminal recovery cannot reach agent-server — retrying; restart the server if this persists'
      : `agent-server unreachable at ${SERVER} — retrying`, 'err')
  }
}
  connect()
}

void main()
