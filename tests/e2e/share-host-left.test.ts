/**
 * E2E — share guest recovers the UI when the host connection is lost mid-reply.
 *
 * Real /share.html guest page: real DOM, real guest message/state handlers.
 * Signaling (WebSocket) and transport (RTCPeerConnection / DataChannel) are
 * FAKE and installed before page scripts — no relay, no real WebRTC, no model,
 * no engine. The room id is a valid room-url token so the page takes the GUEST
 * branch (`roleFor`), not the host branch.
 */
import { afterAll, beforeAll, describe, test } from 'vitest'
import { BASE, newPage, startHarness, stopHarness } from './harness.js'

// room-url ROOM_ID: 16-64 chars of [A-Za-z0-9_-]. A shorter token falls through
// to the host branch and this test would never reach the guest at all.
const ROOM = 'testroom1234567890abcd'

beforeAll(async () => { await startHarness() }, 60_000)
afterAll(async () => { await stopHarness() })

async function openGuest() {
  const page = await newPage('/about:blank', { waitForGate: false })
  await page.evaluateOnNewDocument(() => {
    class FakeWS {
      static last: FakeWS | null = null
      url: string
      readyState = 1
      onopen: ((ev?: any) => void) | null = null
      onmessage: ((ev: { data: string }) => void) | null = null
      onclose: ((ev?: any) => void) | null = null
      sent: string[] = []
      constructor(url: string) { this.url = url; FakeWS.last = this; setTimeout(() => this.onopen?.({}), 0) }
      send(data: string) { this.sent.push(String(data)) }
      close() { this.readyState = 3; this.onclose?.({}) }
      _emit(obj: unknown) { this.onmessage?.({ data: JSON.stringify(obj) }) }
    }
    class FakeDC {
      label: string
      readyState = 'open'
      onmessage: ((ev: { data: string }) => void) | null = null
      onclose: (() => void) | null = null
      sent: string[] = []
      constructor(label: string) { this.label = label }
      send(data: string) { this.sent.push(String(data)) }
      addEventListener() {}
      close() { if (this.readyState === 'closed') return; this.readyState = 'closed'; this.onclose?.() }
    }
    class FakePC {
      static last: FakePC | null = null
      onicecandidate: ((e: any) => void) | null = null
      ondatachannel: ((e: { channel: any }) => void) | null = null
      localDescription: any = null
      dc: FakeDC
      constructor() {
        FakePC.last = this
        this.dc = new FakeDC('chat')
        // Deliver the chat channel asynchronously, as real WebRTC does. Set
        // `__fakeChatDc` only AFTER the page's handler has run: that handler
        // is what assigns the guest's `dc`, and the guest's submit() silently
        // returns while `dc` is null (share.ts `if (!text || live || !dc || ...) return`).
        setTimeout(() => {
          if (!this.ondatachannel) return
          this.ondatachannel({ channel: this.dc })
          ;(window as any).__fakeChatDc = true
        }, 0)
      }
      addEventListener() {}
      close() {
        const dc = this.dc
        // Real pc.close() closes its data channels asynchronously.
        setTimeout(() => dc.close(), 0)
      }
      async setRemoteDescription() {}
      async createAnswer() { return { type: 'answer', sdp: 'x' } }
      async setLocalDescription(d: any) { this.localDescription = d }
      async addIceCandidate() {}
    }
    ;(window as any).__FakeWS = FakeWS
    ;(window as any).__FakePC = FakePC
    ;(window as any).WebSocket = FakeWS as any
    ;(window as any).RTCPeerConnection = FakePC as any
  })
  await page.goto(`${BASE}/share.html#${ROOM}`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => typeof (window as any).__guestFrame === 'function', { timeout: 15_000 })
  // The fake peer announces the chat channel on a timer, while the injected
  // info frame below enables the composer. Wait for the handler to have run
  // (so the guest's `dc` exists) BEFORE arming it — otherwise a loaded runner
  // can click send into submit()'s `!dc` guard, which returns silently and
  // leaves the page non-generating until the wait times out. Observed on CI
  // run 52327537017: "normal completion still settles (control)" timed out
  // at line 207 with `.cs-generating` never set.
  await page.waitForFunction(() => (window as any).__fakeChatDc === true, { timeout: 5_000 })
  // A host info frame makes the guest ready (enables the composer).
  await page.evaluate(() => {
    ;(window as any).__guestFrame({
      type: 'info', name: 'TestModel', params: '4B', rateLabel: '', tag: '4-bit',
      param: 'qwen35', specId: 'qwen35', ctx: 4096,
    })
  })
  await page.waitForFunction(() => {
    const inp = document.getElementById('inp') as HTMLTextAreaElement | null
    return !!inp && inp.disabled === false
  }, { timeout: 5_000 })
  return page
}

/** Start a reply and stream a partial text frame. */
async function sendPartial(page: import('puppeteer').Page, text = 'partial') {
  await page.type('#inp', 'hello')
  await page.click('#btn')
  await page.waitForFunction(() => {
    const root = document.querySelector('.cs-root')
    const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
    return !!root?.classList.contains('cs-generating') && !!stop && !stop.hidden
  }, { timeout: 5_000 })
  await page.evaluate((t) => {
    ;(window as any).__guestFrame({ type: 'text', id: 1, full: t })
  }, text)
  await page.waitForFunction((t) => (document.body.textContent ?? '').includes(t), { timeout: 5_000 }, text)
}

/** State after the connection was lost mid-reply: partial text kept, an
 *  explicit interruption banner, generating/thinking cleared, composer idle
 *  but the input still disabled until a host reconnects. */
async function expectInterrupted(page: import('puppeteer').Page, text = 'partial') {
  await page.waitForFunction((t) => {
    const root = document.querySelector('.cs-root')
    const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
    const send = document.getElementById('btn') as HTMLButtonElement | null
    const inp = document.getElementById('inp') as HTMLTextAreaElement | null
    const notice = document.querySelector('.truncation')?.textContent ?? ''
    const aiMsgs = document.querySelectorAll('.msg.ai')
    return (document.body.textContent ?? '').includes(t)
      && /interrupted/i.test(notice)
      && aiMsgs.length === 1
      && !root?.classList.contains('cs-generating')
      && !root?.classList.contains('cs-thinking')
      && !!stop?.hidden
      && !!send && !send.hidden
      && !!inp?.disabled
  }, { timeout: 5_000 }, text)
}

describe('share guest host-loss mid-generation', () => {
  test('host-left keeps the partial reply, flags interruption and settles the composer', async () => {
    const page = await openGuest()
    await sendPartial(page, 'partial reply')

    await page.evaluate(() => { (window as any).__FakeWS.last._emit({ type: 'host-left' }) })

    await expectInterrupted(page, 'partial reply')

    // A second host-left must not duplicate the bubble or the notice.
    await page.evaluate(() => { (window as any).__FakeWS.last._emit({ type: 'host-left' }) })
    const counts = await page.evaluate(() => ({
      ai: document.querySelectorAll('.msg.ai').length,
      notice: document.querySelectorAll('.truncation').length,
    }))
    if (counts.ai !== 1 || counts.notice !== 1) throw new Error(`duplicate after second host-left: ${JSON.stringify(counts)}`)

    await page.close()
  }, 30_000)

  test('host-left before the first token still settles the thinking bubble', async () => {
    const page = await openGuest()
    await page.type('#inp', 'hello')
    await page.click('#btn')
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
      return !!root?.classList.contains('cs-generating') && !!stop && !stop.hidden
    }, { timeout: 5_000 })

    await page.evaluate(() => { (window as any).__FakeWS.last._emit({ type: 'host-left' }) })

    await expectInterrupted(page, '')
    await page.close()
  }, 30_000)

  test('datachannel close mid-generation keeps the partial reply and settles', async () => {
    const page = await openGuest()
    await sendPartial(page, 'dc partial')

    await page.evaluate(() => { (window as any).__FakePC.last.dc.close() })

    await expectInterrupted(page, 'dc partial')
    await page.close()
  }, 30_000)

  test('host-changed still settles, then a new host re-enables the composer (control)', async () => {
    const page = await openGuest()
    await sendPartial(page, 'changing')

    await page.evaluate(() => { (window as any).__FakeWS.last._emit({ type: 'host-changed' }) })
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const inp = document.getElementById('inp') as HTMLTextAreaElement | null
      const send = document.getElementById('btn') as HTMLButtonElement | null
      return !root?.classList.contains('cs-generating')
        && !root?.classList.contains('cs-thinking')
        && !!inp?.disabled
        && !!send?.disabled
        && (document.body.textContent ?? '').includes('changing')
    }, { timeout: 5_000 })

    // The replacement host's info frame makes the guest ready again.
    await page.evaluate(() => {
      ;(window as any).__guestFrame({
        type: 'info', name: 'TestModel', params: '4B', rateLabel: '', tag: '4-bit',
        param: 'qwen35', specId: 'qwen35', ctx: 4096,
      })
    })
    await page.waitForFunction(() => {
      const inp = document.getElementById('inp') as HTMLTextAreaElement | null
      return !!inp && inp.disabled === false
    }, { timeout: 5_000 })
    await page.close()
  }, 30_000)

  test('normal completion still settles (control)', async () => {
    const page = await openGuest()
    await page.type('#inp', 'hello')
    await page.click('#btn')
    await page.waitForFunction(() => document.querySelector('.cs-root')?.classList.contains('cs-generating'), { timeout: 5_000 })
    await page.evaluate(() => {
      ;(window as any).__guestFrame({ type: 'text', id: 1, full: 'done reply' })
      ;(window as any).__guestFrame({ type: 'done', id: 1, tokens: 2, tps: 10 })
    })
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const send = document.getElementById('btn') as HTMLButtonElement | null
      const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
      const inp = document.getElementById('inp') as HTMLTextAreaElement | null
      return (document.body.textContent ?? '').includes('done reply')
        && !root?.classList.contains('cs-generating')
        && !root?.classList.contains('cs-thinking')
        && !!stop?.hidden
        && !!send && !send.hidden
        && !!inp && inp.disabled === false
    }, { timeout: 5_000 })
    await page.close()
  }, 30_000)
})
