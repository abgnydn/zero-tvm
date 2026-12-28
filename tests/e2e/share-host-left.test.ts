/**
 * E2E — share guest recovers UI when the host leaves mid-generation.
 *
 * Real page (/share.html#room), real DOM/state handlers. Signaling and
 * datachannel are mocked (no real WebSocket/RTC) so the test is weightless and
 * needs no model.
 */
import { afterAll, beforeAll, describe, test } from 'vitest'
import { BASE, newPage, startHarness, stopHarness } from './harness.js'

beforeAll(async () => { await startHarness() }, 60_000)
afterAll(async () => { await stopHarness() })

async function openGuest() {
  const page = await newPage('/about:blank')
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
      close() { this.readyState = 'closed'; this.onclose?.() }
    }
    class FakePC {
      onicecandidate: ((e: any) => void) | null = null
      ondatachannel: ((e: { channel: any }) => void) | null = null
      localDescription: any = null
      dc: FakeDC
      constructor() {
        this.dc = new FakeDC('chat')
        setTimeout(() => this.ondatachannel?.({ channel: this.dc }), 0)
      }
      addEventListener() {}
      close() {}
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
  await page.goto(`${BASE}/share.html#testr`, { waitUntil: 'domcontentloaded' })
  // wait for guest frame hook installed
  await page.waitForFunction(() => typeof (window as any).__guestFrame === 'function', { timeout: 15000 })
  // fake a host info frame so UI becomes ready
  await page.evaluate(() => {
    ;(window as any).__guestFrame({
      type: 'info', name: 'TestModel', params: '1B', rateLabel: '', tag: '4-bit',
      param: 'qwen35', specId: 'qwen35', ctx: 4096,
    })
  })
  // let offerLocalCopy settle its timeout path in background; not needed for chat
  return page
}

describe('share guest host-left mid-generation', () => {
  test('host-left finalizes partial reply and clears generating state', async () => {
    const page = await openGuest()
    // type and send
    await page.type('#inp', 'hello')
    await page.click('#btn')
    // generating state should be on
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
      return !!root?.classList.contains('cs-generating') && !!stop && !stop.hidden
    }, { timeout: 5000 })
    // stream a partial token
    await page.evaluate(() => { ;(window as any).__guestFrame({ type: 'text', id: 1, full: 'partial' }) })
    await page.waitForFunction(() => document.body.textContent?.includes('partial'), { timeout: 5000 })

    // host leaves mid-generation via signaling
    await page.evaluate(() => { ;(window as any).__FakeWS.last._emit({ type: 'host-left' }) })

    // EXPECTED (red on unfixed): partial content preserved, explicit interruption,
    // generating/thinking cleared, stop hidden, input stays disabled.
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const stop = document.getElementById('stop-btn') as HTMLButtonElement | null
      const send = document.getElementById('btn') as HTMLButtonElement | null
      const inp = document.getElementById('inp') as HTMLTextAreaElement | null
      const body = document.body.textContent ?? ''
      return body.includes('partial')
        && /interrupted|host left/i.test(body)
        && !root?.classList.contains('cs-generating')
        && !root?.classList.contains('cs-thinking')
        && !!stop?.hidden
        && !!send && !send.hidden
        && !!inp?.disabled
    }, { timeout: 5000 })

    await page.close()
  }, 30_000)

  test('normal completion still settles (control)', async () => {
    const page = await openGuest()
    await page.type('#inp', 'hello')
    await page.click('#btn')
    await page.waitForFunction(() => document.querySelector('.cs-root')?.classList.contains('cs-generating'), { timeout: 5000 })
    await page.evaluate(() => {
      ;(window as any).__guestFrame({ type: 'text', id: 1, full: 'done reply' })
      ;(window as any).__guestFrame({ type: 'done', id: 1, tokens: 2, tps: 10 })
    })
    await page.waitForFunction(() => {
      const root = document.querySelector('.cs-root')
      const body = document.body.textContent ?? ''
      return body.includes('done reply') && !root?.classList.contains('cs-generating') && !root?.classList.contains('cs-thinking')
    }, { timeout: 5000 })
    await page.close()
  }, 30_000)
})
