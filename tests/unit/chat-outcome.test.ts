/**
 * ZTVM-039 — browser-chat outcome handling on the REAL `wireChatSurface`.
 *
 * Three defects, each pinned through the real surface with a fake DOM, a fake
 * DecodeEngine and the real PHI3 spec + tokenizer (no GPU, no weights):
 *
 *  (a) a zero-token reply (immediate stop token / OOV readback / no first
 *      token) rendered a BLANK bubble with no notice — `lastStop` exists on
 *      the engine but the chat never read it;
 *  (b) an engine exception was appended to the reply text as
 *      `_[Error: …]_`, so the error was persisted to history and sent back
 *      to the model in the next prompt;
 *  (c) `continueTurn` had no maxContext guard (runTurn does), so resuming at
 *      the limit silently re-entered the engine with budget 0.
 *
 * Red on unfixed code: (a) no notice element exists, (b) localStorage
 * contains the error text, (c) the engine is called a second time instead of
 * refusing.
 */

import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { PHI3 } from '../../src/compiler/model-spec.js'
import { createTokenizer } from '../../src/zero-tvm/tokenizer.js'
import type { Tokenizer } from '../../src/zero-tvm/tokenizer.js'

const HERE = dirname(fileURLToPath(import.meta.url))
const tokenizerJson = JSON.parse(
  readFileSync(resolve(HERE, '../tokenizer/tokenizer.json'), 'utf8'),
)
const tokenizer: Tokenizer = createTokenizer(tokenizerJson)
const STORE_KEY = `zt-chat-${PHI3.id}`

// ── Fake DOM ────────────────────────────────────────────────────────────────

class FakeElement {
  [k: string]: any // arbitrary DOM properties the production code sets/reads
  tagName: string
  className = ''
  textContent = ''
  innerHTML = ''
  value = ''
  hidden = false
  disabled = false
  type = ''
  placeholder = ''
  style: Record<string, string> = {}
  scrollHeight = 0
  scrollTop = 0
  clientHeight = 0
  dataset: Record<string, string> = {}
  children: FakeElement[] = []
  listeners: Record<string, Array<(ev: any) => void>> = {}
  private selectors = new Map<string, FakeElement>()
  constructor(tag: string) { this.tagName = tag }
  classList = {
    add: (...c: string[]) => { this.className = `${this.className} ${c.join(' ')}`.trim() },
    remove: (...c: string[]) => { this.className = this.className.split(/\s+/).filter((x) => x && !c.includes(x)).join(' ') },
    contains: (c: string) => this.className.split(/\s+/).includes(c),
    toggle: (c: string, force?: boolean) => {
      const has = this.classList.contains(c)
      const on = force ?? !has
      if (on) this.classList.add(c); else this.classList.remove(c)
      return on
    },
  }
  addEventListener(type: string, fn: (ev: any) => void) { (this.listeners[type] ??= []).push(fn) }
  removeEventListener() {}
  dispatch(type: string, ev: any = { preventDefault() {} }) {
    for (const fn of this.listeners[type] ?? []) fn(ev)
  }
  appendChild<T extends FakeElement>(c: T): T { this.children.push(c); return c }
  append(...nodes: unknown[]) { for (const n of nodes) this.appendChild(n as FakeElement) }
  insertBefore<T extends FakeElement>(c: T): T { this.children.push(c); return c }
  replaceChildren(...nodes: unknown[]) { this.children = nodes as FakeElement[] }
  remove() {}
  setAttribute() {}
  focus() {}
  closest() { return null }
  querySelector(sel: string): FakeElement {
    if (!this.selectors.has(sel)) this.selectors.set(sel, new FakeElement('div'))
    return this.selectors.get(sel)!
  }
  querySelectorAll() { return [] as FakeElement[] }
  requestSubmit() { this.dispatch('submit') }
}

const created: FakeElement[] = []
let currentStore = new Map<string, string>()
function installGlobals(store?: Map<string, string>) {
  created.length = 0
  currentStore = store ?? new Map<string, string>()
  const storeRef = currentStore
  const byId = new Map<string, FakeElement>()
  const doc = {
    getElementById(id: string) {
      if (!byId.has(id)) byId.set(id, new FakeElement('div'))
      return byId.get(id)!
    },
    createElement(tag: string) {
      const el = new FakeElement(tag)
      created.push(el)
      return el
    },
    createDocumentFragment() {
      const el = new FakeElement('#fragment')
      created.push(el)
      return el
    },
    createTextNode(text: string) {
      const el = new FakeElement('#text')
      el.textContent = text
      created.push(el)
      return el
    },
    querySelectorAll() { return [] as FakeElement[] },
    addEventListener() {},
  }
  ;(globalThis as any).document = doc
  ;(globalThis as any).localStorage = {
    getItem: (k: string) => storeRef.get(k) ?? null,
    setItem: (k: string, v: string) => { storeRef.set(k, v) },
    removeItem: (k: string) => { storeRef.delete(k) },
  }
  ;(globalThis as any).location = { search: '', href: 'http://localhost/', hash: '' }
  ;(globalThis as any).window = globalThis // bench-console assigns window.bench at wire time
  ;(globalThis as any).matchMedia = () => ({ matches: true, addEventListener() {}, removeEventListener() {} })
  ;(globalThis as any).requestAnimationFrame = (cb: (t: number) => void) => { cb(0); return 0 }
  ;(globalThis as any).cancelAnimationFrame = () => {}
  return { doc, store }
}

const flush = () => new Promise((r) => setTimeout(r, 0))
const id = (i: string) => (globalThis as any).document.getElementById(i) as FakeElement
const storedTurns = (): Array<{ role: string; content: string; ids?: number[]; notice?: string }> =>
  JSON.parse((globalThis as any).localStorage.getItem(STORE_KEY) ?? '[]')
const assistantTurn = () => storedTurns().find((t) => t.role === 'assistant')
/** Notice banners chat-ui builds (className 'truncation') with their label text. */
const notices = () =>
  created.filter((e) => e.className.includes('truncation') && !e.className.includes('truncation-btn'))
    .map((e) => (e.children.find((c) => c.tagName === 'span') as FakeElement | undefined)?.textContent ?? '')
const continueButton = () => created.find((e) => e.className.includes('truncation-btn'))

// ── Fake engine ─────────────────────────────────────────────────────────────

type Script = 'zero-stop' | 'zero-oov' | 'zero-null' | 'throw' | 'throw-null' | 'one-then-stop'
function fakeEngine() {
  let script: Script = 'zero-stop'
  let lastStop: { id: number; generated: number; stop: boolean; inVocab: boolean } | null = null
  const calls: Array<{ prompt: number[]; budget: number; resolve: (ids: number[]) => void }> = []
  const engine = {
    maxContext: 1_000_000,
    generatePipelined(
      prompt: number[],
      budget: number,
      onToken: (id: number) => void,
    ): Promise<number[]> {
      if (budget <= 0) {
        calls.push({ prompt, budget, resolve: () => {} }) // the real engine refuses here — record it
        return Promise.resolve([])
      }
      if (script === 'throw') return Promise.reject(new Error('boom'))
      if (script === 'throw-null') return Promise.reject(null) // falsy rejection
      if (script === 'zero-stop') {
        lastStop = { id: 100, generated: 0, stop: true, inVocab: true }
        return Promise.resolve([])
      }
      if (script === 'zero-oov') {
        lastStop = { id: -1, generated: 0, stop: false, inVocab: false }
        return Promise.resolve([])
      }
      if (script === 'zero-null') {
        lastStop = null
        return Promise.resolve([])
      }
      onToken(42)
      return new Promise<number[]>((resolve) => { calls.push({ prompt, budget, resolve: () => resolve([42]) }) })
    },
    getLastStop() { return lastStop },
  }
  return { engine, calls, setScript: (s: Script) => { script = s } }
}

// ── Wiring helper ───────────────────────────────────────────────────────────

async function wire(opts: { logs: string[]; engine: any }) {
  const { wireChatSurface } = await import('../../src/zero-tvm/chat-flow.js')
  wireChatSurface({
    spec: PHI3,
    tokenizer,
    engine: opts.engine,
    log: (m) => opts.logs.push(m),
    onPhase: () => {},
  })
}

function submit(text: string) {
  const inp = id('inp')
  inp.value = text
  inp.dispatch('input')
  id('composer').dispatch('submit')
}

async function until(cond: () => boolean, what: string) {
  for (let i = 0; i < 200; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timeout waiting for ${what}`)
}

// ── Tests ───────────────────────────────────────────────────────────────────

describe('chat outcome handling (ZTVM-039)', () => {
  let logs: string[]
  let eng: ReturnType<typeof fakeEngine>

  beforeEach(() => {
    installGlobals()
    logs = []
    eng = fakeEngine()
  })
  afterEach(() => {
    delete (globalThis as any).document
    delete (globalThis as any).localStorage
  })

  it('shows a stop-token notice for an immediate stop with zero tokens', async () => {
    eng.setScript('zero-stop')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => notices().length > 0 || logs.some((l) => l.includes('Prompt:')), 'the turn to finish')
    await flush()
    const text = notices()[0] ?? ''
    expect(text, 'a zero-token reply must not be a blank bubble').not.toBe('')
    expect(text).toMatch(/stop token/i)
  })

  it('shows an out-of-vocabulary notice for a zero-token OOV readback', async () => {
    eng.setScript('zero-oov')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => notices().length > 0 || logs.some((l) => l.includes('Prompt:')), 'the turn to finish')
    await flush()
    const text = notices()[0] ?? ''
    expect(text, 'a zero-token reply must not be a blank bubble').not.toBe('')
    expect(text).toMatch(/out-of-vocabulary/i)
  })

  it('keeps engine errors out of history and shows them as a notice instead', async () => {
    eng.setScript('throw')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => logs.some((l) => l.includes('Error:')), 'the engine error to surface')
    await flush()
    // (b) the persisted assistant turn must NOT contain the error text —
    // it would be sent back to the model as something the assistant "said".
    const stored = JSON.parse((globalThis as any).localStorage.getItem(STORE_KEY) ?? '[]')
    const assistant = stored.find((t: { role: string }) => t.role === 'assistant')
    expect(assistant, 'the turn is committed').toBeDefined()
    expect(assistant.content, 'history must not carry the engine error').not.toContain('[')
    expect(assistant.content).not.toContain('Error')
    // The error must still be VISIBLE to the user, as a notice under the reply.
    const text = notices().join(' | ')
    expect(text).toContain('boom')
  })

  it('refuses continueTurn at the context limit instead of re-entering the engine', async () => {
    eng.setScript('one-then-stop')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => eng.calls.length === 1, 'the first engine call')
    // User presses Stop mid-generation → the Stopped notice carries Continue.
    id('stop-btn').dispatch('click')
    eng.calls[0].resolve([42])
    await until(() => continueButton() !== undefined, 'the Continue button')
    // The next resume prompt is prompt.length + 1 tokens (the reply's ids).
    eng.engine.maxContext = eng.calls[0].prompt.length + 1
    continueButton()!.dispatch('click')
    await flush()
    // (c) RED: no guard → a second engine call with budget 0, and a generic
    // "Cut off" notice instead of the explicit refusal.
    expect(eng.calls, 'continueTurn must not re-enter the engine at the limit').toHaveLength(1)
    const text = notices().join(' | ')
    expect(text).toContain('Context full — the conversation')
    expect(logs.some((l) => l.includes('Context full — the conversation'))).toBe(true)
  })

  // ── Owner-hold additions (2026-12-27): reload metadata, falsy rejection,
  //    and preservation controls for success / partial stop / refusal. ──────

  it('restores the failure notice after a reload while content stays prompt-clean', async () => {
    eng.setScript('throw')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => logs.some((l) => l.includes('Error:')), 'the engine error')
    await flush()
    const fresh = assistantTurn()
    expect(fresh, 'the turn is committed').toBeDefined()
    expect(fresh!.content, 'prompt content must stay clean').not.toContain('Error')
    expect(String(fresh!.notice ?? ''), 'outcome metadata is stored separately').toContain('boom')
    // Reload: SAME storage, fresh DOM — wireChatSurface re-runs restoreHistory().
    installGlobals(currentStore)
    logs.length = 0
    await wire({ logs, engine: eng.engine })
    await flush()
    expect(notices().join(' | '), 'the banner must survive a reload').toContain('boom')
    // An error offers no Continue (there is nothing to resume).
    expect(created.some((e) => e.className.includes('truncation-btn'))).toBe(false)
  })

  it('still reports an explicit failure when the engine rejects with a falsy value', async () => {
    eng.setScript('throw-null')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => logs.some((l) => l.includes('Error:')), 'the falsy rejection')
    await flush()
    expect(notices().join(' | '), 'null rejection is still a failure').toContain('the reply failed')
    expect(assistantTurn()!.content).not.toContain('Error')
  })

  it('normal success keeps content, the regenerate action, and a clean reload', async () => {
    eng.setScript('one-then-stop')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => eng.calls.length === 1, 'the engine call')
    eng.calls[0].resolve([42])
    await until(() => assistantTurn() !== undefined, 'the committed turn')
    await flush()
    const a = assistantTurn()!
    expect(a.content).toBe(tokenizer.decode([42]))
    expect(a.ids).toEqual([42])
    expect(a.notice).toBeUndefined() // a normal reply earns no banner
    expect(
      created.some((e) => e.className.includes('action-btn') && String(e.innerHTML).includes('Regenerate')),
      'Regenerate stays available',
    ).toBe(true)
    installGlobals(currentStore)
    logs.length = 0
    await wire({ logs, engine: eng.engine })
    await flush()
    expect(assistantTurn()!.content).toBe(tokenizer.decode([42]))
    expect(notices()).toEqual([])
    expect(
      created.some((e) => String(e.innerHTML).includes('Regenerate')),
      'the restored last reply still offers Regenerate',
    ).toBe(true)
  })

  it('partial stop keeps its content and Continue action; reload keeps content and the banner', async () => {
    eng.setScript('one-then-stop')
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => eng.calls.length === 1, 'the engine call')
    id('stop-btn').dispatch('click')
    eng.calls[0].resolve([42])
    await until(() => notices().join(' | ').includes('Stopped'), 'the stopped notice')
    await flush()
    const a = assistantTurn()!
    expect(a.content, 'the partial reply survives').toBe(tokenizer.decode([42]))
    expect(String(a.notice ?? ''), 'the stopped banner is stored as metadata').toContain('Stopped')
    expect(continueButton(), 'Continue is offered live').toBeDefined()
    installGlobals(currentStore)
    logs.length = 0
    await wire({ logs, engine: eng.engine })
    await flush()
    expect(assistantTurn()!.content, 'content survives the reload').toBe(tokenizer.decode([42]))
    expect(notices().join(' | '), 'the banner survives the reload').toContain('Stopped')
    // Documented pre-existing limit: the Continue BUTTON does not survive a
    // reload (the cut flag is not stored) — only the text does.
    expect(continueButton()).toBeUndefined()
  })

  it('runTurn refuses an over-limit conversation without entering the engine', async () => {
    eng.engine.maxContext = 1 // any real prompt is >= 1 token
    await wire({ logs, engine: eng.engine })
    submit('hi')
    await until(() => logs.some((l) => l.includes('Context full — the conversation')), 'the refusal')
    await flush()
    expect(eng.calls, 'the engine is never entered').toHaveLength(0)
    const rendered = created.some((e) => {
      const t = String(e.textContent ?? '') + String(e.innerHTML ?? '')
      return t.includes('Context full — the conversation')
    })
    expect(rendered, 'the refusal text is rendered').toBe(true)
  })
})
