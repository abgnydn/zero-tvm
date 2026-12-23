/**
 * E2E — responsive layout + touch UX guard (all sizes).
 *
 * The 2026-12-22 multi-viewport audit found:
 *   - at 1024x768 the desktop three-column grid left the stage 124px wide and
 *     the 340px ENTER slab overlapped the roster;
 *   - at 1280x720 / 1366x768 the title wrapped to two lines and the stage
 *     collapsed to 107 / 154px tall;
 *   - on phones the initial paint called scrollIntoView on the selected roster
 *     card, scrolling the window past the nameplate on short viewports;
 *   - phone controls were 21px text links and 27px variant chips;
 *   - docs.html dumped its full sidebar above the article on phones;
 *   - zero-tvm.html's header grid grew to 444px inside a 390px viewport.
 *
 * These tests pin the fixed behaviour: no horizontal overflow, the nameplate
 * visible at scrollY 0, the product value proposition visible above the fold
 * on load (and hidden in chat/swarm modes), non-overlapping
 * stage/CTA/panel/roster, usable stage height, single-line desktop titles
 * across the roster, 40px touch targets, a collapsible mobile docs TOC, and a
 * chat header that fits a phone.
 */

import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import { newPage, startHarness, stopHarness } from './harness.js'

beforeAll(async () => {
  await startHarness()
}, 60_000)

afterAll(async () => {
  await stopHarness()
})

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

const VIEWPORTS: Array<{ name: string; w: number; h: number; mobile: boolean }> = [
  { name: 'phone-360', w: 360, h: 740, mobile: true },
  { name: 'phone-390', w: 390, h: 844, mobile: true },
  { name: 'phone-430', w: 430, h: 932, mobile: true },
  { name: 'phone-landscape', w: 844, h: 390, mobile: true },
  { name: 'phone-landscape-small', w: 667, h: 375, mobile: true },
  { name: 'tablet-768', w: 768, h: 1024, mobile: true },
  { name: 'tablet-1024', w: 1024, h: 768, mobile: true },
  { name: 'laptop-1280', w: 1280, h: 720, mobile: false },
  { name: 'laptop-1366', w: 1366, h: 768, mobile: false },
  { name: 'desktop-1440', w: 1440, h: 900, mobile: false },
  { name: 'desktop-1920', w: 1920, h: 1080, mobile: false },
]

describe('landing layout across phone/tablet/laptop/desktop sizes', () => {
  test('no overflow, no overlap, visible nameplate and usable stage at every size', async () => {
    const page = await newPage('/', { waitForGate: false })
    try {
      // Skip the 2.6s intro on the desktop loops; set once for the origin.
      await page.evaluate(() => { try { sessionStorage.setItem('zt-intro', '1') } catch {} })
      for (const v of VIEWPORTS) {
        await page.setViewport({
          width: v.w, height: v.h, deviceScaleFactor: v.mobile ? 2 : 1,
          isMobile: v.mobile, hasTouch: v.mobile,
        })
        await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
        await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
        await sleep(v.mobile ? 250 : 450)

        const m = await page.evaluate(() => {
          const vis = (el: Element): boolean => {
            const s = getComputedStyle(el)
            const r = el.getBoundingClientRect()
            return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0
          }
          const rect = (sel: string): DOMRect | null =>
            document.querySelector(sel)?.getBoundingClientRect() ?? null
          const overlap = (a: DOMRect | null, b: DOMRect | null): number => {
            if (!a || !b) return 0
            const x = Math.min(a.right, b.right) - Math.max(a.left, b.left)
            const y = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)
            return x > 1 && y > 1 ? Math.round(x * y) : 0
          }
          const plate = rect('.mb-plate')
          const stage = rect('.mb-stage')
          const cta = rect('.cs-enter')
          const ctaBtn = rect('.cs-enter .mb-cta')
          const roster = rect('.mb-roster')
          const panel = rect('.mb-panel')
          const nav = rect('.nav')
          // The product value proposition: persistent header above the
          // nameplate, not hidden/decorative, the page's one h1.
          const valueEl = document.querySelector<HTMLElement>('.cs-value')
          const valueMain = document.querySelector<HTMLElement>('.cs-value-main')
          const valueRect = valueEl ? valueEl.getBoundingClientRect() : null
          const visibleH1s = Array.from(document.querySelectorAll('h1')).filter(vis)
          const value = valueEl && valueRect ? {
            top: Math.round(valueRect.top),
            bottom: Math.round(valueRect.bottom),
            visible: vis(valueEl),
            text: (valueEl.textContent || '').replace(/\s+/g, ' ').trim(),
            mainVisible: valueMain ? vis(valueMain) : false,
            mainTag: valueMain?.tagName ?? null,
            headingCount: visibleH1s.length,
            ariaHidden: valueEl.getAttribute('aria-hidden'),
            overlapPlate: overlap(valueRect, plate),
            overlapStage: overlap(valueRect, stage),
            overlapCta: overlap(valueRect, cta),
            overlapNav: overlap(valueRect, nav),
          } : null
          const targets = Array.from(document.querySelectorAll(
            '.nav a, footer a, .mb-cta, .mb-cta-room, .mb-variant, .cs-verbs-split-btn, .mb-dot, .mb-arrow',
          )).filter(vis).map((el) => {
            const r = el.getBoundingClientRect()
            return {
              cls: el.className.toString().slice(0, 32),
              text: (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 22),
              w: Math.round(r.width), h: Math.round(r.height),
            }
          })
          // Text centres of the visible nav labels: on phones Swarm and Docs
          // are both shown, and their text must sit on one centre line.
          const navLinks = Array.from(document.querySelectorAll<HTMLElement>('.nav-links a')).filter(vis).map((a) => {
            const range = document.createRange()
            range.selectNodeContents(a)
            const tr = range.getBoundingClientRect()
            return { text: (a.textContent || '').trim(), center: Math.round((tr.top + tr.height / 2) * 10) / 10, height: tr.height }
          })
          return {
            innerW: innerWidth, innerH: innerHeight,
            docW: document.documentElement.scrollWidth,
            scrollY: window.scrollY,
            plateTop: plate ? Math.round(plate.top) : null,
            plateBottom: plate ? Math.round(plate.bottom) : null,
            value,
            stageH: stage ? Math.round(stage.height) : 0,
            ctaBottom: ctaBtn ? Math.round(ctaBtn.bottom) : null,
            ctaRoster: overlap(cta, roster),
            ctaPanel: overlap(cta, panel),
            ctaStage: overlap(cta, stage),
            panelRoster: overlap(panel, roster),
            smallTargets: targets.filter((t) => t.h < 40 || t.w < 40),
            navLinks,
          }
        })

        const at = `${v.name} (${v.w}x${v.h})`
        expect(m.docW, `${at}: page scrolls horizontally`).toBeLessThanOrEqual(m.innerW + 1)
        expect(m.scrollY, `${at}: initial load scrolled the page`).toBe(0)
        expect(m.plateTop, `${at}: nameplate pushed offscreen`).not.toBeNull()
        expect(m.plateTop!, `${at}: nameplate above viewport`).toBeGreaterThanOrEqual(0)
        expect(m.plateBottom!, `${at}: nameplate below viewport`).toBeLessThanOrEqual(m.innerH)
        expect(m.ctaRoster, `${at}: ENTER overlaps the roster`).toBe(0)
        expect(m.ctaPanel, `${at}: ENTER overlaps the sheet`).toBe(0)
        expect(m.ctaStage, `${at}: ENTER overlaps the stage`).toBe(0)
        expect(m.panelRoster, `${at}: sheet overlaps the roster`).toBe(0)
        // The value proposition is ABOVE THE FOLD ON LOAD at every size.
        expect(m.value, `${at}: value proposition header missing`).not.toBeNull()
        const val = m.value!
        expect(val.visible, `${at}: value proposition hidden`).toBe(true)
        expect(val.top, `${at}: value proposition starts above the viewport`).toBeGreaterThanOrEqual(0)
        expect(val.bottom, `${at}: value proposition below the fold (${val.top}..${val.bottom} of ${m.innerH})`)
          .toBeLessThanOrEqual(m.innerH)
        expect(val.mainVisible, `${at}: value proposition headline hidden`).toBe(true)
        expect(val.mainTag, `${at}: value proposition headline is not an h1`).toBe('H1')
        expect(val.headingCount, `${at}: expected exactly one visible h1`).toBe(1)
        expect(val.ariaHidden, `${at}: value proposition aria-hidden`).toBeNull()
        expect(val.text, `${at}: value proposition lost its copy`).toContain('browser')
        expect(val.text).toContain('WGSL')
        expect(val.overlapPlate, `${at}: value proposition overlaps the nameplate`).toBe(0)
        expect(val.overlapStage, `${at}: value proposition overlaps the stage`).toBe(0)
        expect(val.overlapCta, `${at}: value proposition overlaps ENTER`).toBe(0)
        expect(val.overlapNav, `${at}: value proposition overlaps the nav`).toBe(0)
        expect(m.stageH, `${at}: stage collapsed`).toBeGreaterThanOrEqual(m.innerH >= 650 ? 180 : 70)
        if (v.mobile) {
          expect(m.ctaBottom, `${at}: ENTER slab below the first screen`).not.toBeNull()
          expect(m.ctaBottom!, `${at}: ENTER slab below the first screen`).toBeLessThanOrEqual(m.innerH + 1)
          expect(m.smallTargets, `${at}: touch targets under 40px: ${JSON.stringify(m.smallTargets)}`).toEqual([])
          const navVisible = m.navLinks.filter((l) => l.height > 0)
          expect(navVisible.length, `${at}: nav lost a link`).toBeGreaterThanOrEqual(2)
          const centers = navVisible.map((l) => l.center)
          const spread = Math.max(...centers) - Math.min(...centers)
          expect(spread, `${at}: nav labels misaligned vertically: ${JSON.stringify(navVisible)}`)
            .toBeLessThanOrEqual(1)
        }
      }
    } finally {
      await page.close()
    }
  }, 120_000)

  test('first desktop load reveals the value proposition above the fold, and in-place modes hide it', async () => {
    // Separate tab → fresh sessionStorage, so the splash path runs.
    const page = await newPage('/', { waitForGate: false })
    try {
      await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1, isMobile: false, hasTouch: false })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
      // The first visit takes the splash branch (it records zt-intro) and the
      // overlay must clear on its own so the header underneath is visible.
      await page.waitForFunction(() => !document.querySelector('.cs-splash'), { timeout: 8_000 })
      const first = await page.evaluate(() => {
        const intro = sessionStorage.getItem('zt-intro')
        const el = document.querySelector<HTMLElement>('.cs-value')!
        const r = el.getBoundingClientRect()
        const main = document.querySelector<HTMLElement>('.cs-value-main')
        return {
          intro,
          visible: getComputedStyle(el).display !== 'none' &&
            getComputedStyle(el).visibility !== 'hidden',
          top: Math.round(r.top), bottom: Math.round(r.bottom),
          mainText: main?.textContent ?? '',
        }
      })
      expect(first.intro, 'first visit did not take the splash branch').toBe('1')
      expect(first.visible, 'value proposition hidden after the splash cleared').toBe(true)
      expect(first.top).toBeGreaterThanOrEqual(0)
      expect(first.bottom).toBeLessThanOrEqual(900)
      expect(first.mainText).toContain('browser tab')

      // In-place chat / decision console / swarm builder: the select screen's
      // header yields (it must not sit over the conversation or builder).
      const mode = await page.evaluate(() => {
        const root = document.querySelector<HTMLElement>('#models .cs-root')!
        const value = document.querySelector<HTMLElement>('.cs-value')!
        const shown = (): boolean => getComputedStyle(value).display !== 'none'
        const base = shown()
        root.classList.add('cs-chatting'); const chatting = shown(); root.classList.remove('cs-chatting')
        root.classList.add('cs-deciding'); const deciding = shown(); root.classList.remove('cs-deciding')
        root.classList.add('cs-swarm'); const swarm = shown(); root.classList.remove('cs-swarm')
        return { base, chatting, deciding, swarm }
      })
      expect(mode.base).toBe(true)
      expect(mode.chatting, 'value header still shown in chat mode').toBe(false)
      expect(mode.deciding, 'value header still shown in decision mode').toBe(false)
      expect(mode.swarm, 'value header still shown in swarm mode').toBe(false)
    } finally {
      await page.close()
    }
  }, 60_000)

  test('landscape phone keeps scrollY at 0 when the selection wraps to the last roster card', async () => {
    const page = await newPage('/', { waitForGate: false })
    try {
      await page.setViewport({ width: 844, height: 390, deviceScaleFactor: 2, isMobile: true, hasTouch: true })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
      await sleep(250)
      const m = await page.evaluate(async () => {
        const root = document.querySelector<HTMLElement>('#models .cs-root')!
        const rail = document.querySelector<HTMLElement>('.mb-roster')!
        const before = {
          scrollY: window.scrollY,
          selected: document.querySelector('.mb-dot[aria-selected="true"]')?.getAttribute('data-i'),
          railLeft: rail.scrollLeft,
        }
        document.querySelector<HTMLElement>('.mb-arrow[data-dir="-1"]')?.click()
        // go() updates the DOM synchronously; a short timer gives layout a beat
        // without depending on rAF, which a headless page can throttle.
        await new Promise<void>((r) => setTimeout(r, 50))
        const sel = document.querySelector<HTMLElement>('.mb-dot[aria-selected="true"]')!
        const sr = sel.getBoundingClientRect(), rr = rail.getBoundingClientRect()
        return {
          before,
          after: {
            scrollY: window.scrollY,
            selected: sel.getAttribute('data-i'),
            railLeft: rail.scrollLeft,
            cardVisible: sr.left >= rr.left - 1 && sr.right <= rr.right + 1,
            rootTop: Math.round(root.getBoundingClientRect().top),
          },
        }
      })
      expect(m.before.scrollY).toBe(0)
      expect(m.after.scrollY, 'selection change scrolled the window').toBe(0)
      expect(m.after.selected).not.toBe(m.before.selected)
      expect(m.after.cardVisible, 'selected roster card not brought into the rail viewport').toBe(true)
      expect(m.after.railLeft, 'landscape rail did not scroll internally').toBeGreaterThan(0)
    } finally {
      await page.close()
    }
  }, 60_000)

  test('desktop nameplate stays one line and inside its plate for every roster entry at 1280x720', async () => {
    const page = await newPage('/', { waitForGate: false })
    try {
      await page.setViewport({ width: 1280, height: 720, deviceScaleFactor: 1, isMobile: false, hasTouch: false })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
      await page.evaluate(() => document.querySelector('.cs-splash')?.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })))
      await sleep(250)
      const result = await page.evaluate(async () => {
        const count = document.querySelectorAll('.mb-dot').length
        const names: string[] = []
        const bad: Array<{ name: string; lines: number; left: number; right: number; plateL: number; plateR: number }> = []
        for (let i = 0; i < count; i++) {
          const name = document.querySelector<HTMLElement>('.mb-name')!
          const plate = document.querySelector<HTMLElement>('.mb-plate')!
          const range = document.createRange()
          range.selectNodeContents(name)
          const tops = new Set(Array.from(range.getClientRects()).filter((r) => r.width > 1).map((r) => Math.round(r.top)))
          const nr = name.getBoundingClientRect(), pr = plate.getBoundingClientRect()
          names.push(name.textContent ?? '')
          if (tops.size !== 1 || nr.left < pr.left + 10 || nr.right > pr.right - 10) {
            bad.push({ name: name.textContent ?? '', lines: tops.size, left: Math.round(nr.left), right: Math.round(nr.right), plateL: Math.round(pr.left), plateR: Math.round(pr.right) })
          }
          document.querySelector<HTMLElement>('.mb-arrow[data-dir="1"]')?.click()
          await new Promise<void>((r) => setTimeout(r, 20))
        }
        return { count, names, bad }
      })
      expect(result.count).toBeGreaterThanOrEqual(10)
      expect(result.bad, `nameplate overflow/wrap: ${JSON.stringify(result.bad)}`).toEqual([])
    } finally {
      await page.close()
    }
  }, 60_000)
})

describe('docs and chat pages on small screens', () => {
  test('docs phone hides the TOC behind a 44px toggle and keeps content at the top', async () => {
    const page = await newPage('/docs.html', { waitForGate: false })
    try {
      await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('.toc-toggle', { timeout: 20_000 })
      const closed = await page.evaluate(() => {
        const toggle = document.querySelector<HTMLElement>('.toc-toggle')!
        const aside = document.querySelector<HTMLElement>('#doc-toc')!
        const h1 = document.querySelector<HTMLElement>('h1')!
        return {
          toggleH: Math.round(toggle.getBoundingClientRect().height),
          toggleDisplay: getComputedStyle(toggle).display,
          asideDisplay: getComputedStyle(aside).display,
          h1Top: Math.round(h1.getBoundingClientRect().top),
          hOverflow: document.documentElement.scrollWidth - innerWidth,
        }
      })
      expect(closed.toggleDisplay).not.toBe('none')
      expect(closed.toggleH).toBeGreaterThanOrEqual(44)
      expect(closed.asideDisplay).toBe('none')
      expect(closed.h1Top, 'sidebar still pushes the article down').toBeLessThan(260)
      expect(closed.hOverflow).toBeLessThanOrEqual(1)

      await page.click('.toc-toggle')
      const opened = await page.evaluate(() => {
        const aside = document.querySelector<HTMLElement>('#doc-toc')!
        const links = Array.from(aside.querySelectorAll<HTMLElement>('.sidebar-link'))
        return {
          asideDisplay: getComputedStyle(aside).display,
          expanded: document.querySelector('.toc-toggle')?.getAttribute('aria-expanded'),
          shortLinks: links.filter((l) => l.getBoundingClientRect().height < 40).length,
          lightToc: links.length,
        }
      })
      expect(opened.asideDisplay).toBe('block')
      expect(opened.expanded).toBe('true')
      expect(opened.lightToc).toBeGreaterThan(10)
      expect(opened.shortLinks).toBe(0)
      await page.click('.sidebar-link[href="#intro"]')
      const reclosed = await page.evaluate(() => ({
        display: getComputedStyle(document.querySelector<HTMLElement>('#doc-toc')!).display,
        expanded: document.querySelector('.toc-toggle')?.getAttribute('aria-expanded'),
      }))
      expect(reclosed.display).toBe('none')
      expect(reclosed.expanded).toBe('false')
    } finally {
      await page.close()
    }
  }, 60_000)

  test('docs desktop keeps the fixed sidebar and hides the mobile toggle', async () => {
    const page = await newPage('/docs.html', { waitForGate: false })
    try {
      await page.setViewport({ width: 1366, height: 768, deviceScaleFactor: 1, isMobile: false, hasTouch: false })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      const m = await page.evaluate(() => ({
        toggle: getComputedStyle(document.querySelector<HTMLElement>('.toc-toggle')!).display,
        aside: getComputedStyle(document.querySelector<HTMLElement>('#doc-toc')!).display,
        asideW: Math.round(document.querySelector<HTMLElement>('#doc-toc')!.getBoundingClientRect().width),
      }))
      expect(m.toggle).toBe('none')
      expect(m.aside).toBe('block')
      expect(m.asideW).toBe(260)
    } finally {
      await page.close()
    }
  }, 60_000)

  test('chat page header fits a 390px phone with 40px controls', async () => {
    const page = await newPage('/zero-tvm.html', { waitForGate: false })
    try {
      await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('.app-header', { timeout: 20_000 })
      await sleep(600)
      const m = await page.evaluate(() => {
        const vis = (el: Element): boolean => {
          const s = getComputedStyle(el)
          const r = el.getBoundingClientRect()
          return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0
        }
        const header = document.querySelector<HTMLElement>('.app-header')!
        const hr = header.getBoundingClientRect()
        const controls = Array.from(header.querySelectorAll('.back-link, .model-switch, .header-btn'))
          .filter(vis).map((el) => ({ cls: el.className.toString(), h: Math.round(el.getBoundingClientRect().height), w: Math.round(el.getBoundingClientRect().width) }))
        const over = Array.from(header.querySelectorAll('*')).filter(vis)
          .map((el) => ({ cls: el.className?.toString?.().slice(0, 30), right: Math.round(el.getBoundingClientRect().right) }))
          .filter((x) => x.right > innerWidth + 1)
        const change = document.querySelector<HTMLElement>('.dm-change')
        return {
          innerW: innerWidth,
          headerW: Math.round(hr.width),
          headerRight: Math.round(hr.right),
          headerScroll: header.scrollWidth,
          headerClient: header.clientWidth,
          controls,
          over: over.slice(0, 5),
          docOverflow: document.documentElement.scrollWidth - innerWidth,
          changeH: change ? Math.round(change.getBoundingClientRect().height) : 0,
          dialog: (() => {
            const d = document.querySelector<HTMLElement>('dialog[open]')
            if (!d) return null
            const r = d.getBoundingClientRect()
            return { left: Math.round(r.left), right: Math.round(r.right), w: Math.round(r.width) }
          })(),
        }
      })
      expect(m.headerW).toBeLessThanOrEqual(m.innerW)
      expect(m.headerRight).toBeLessThanOrEqual(m.innerW)
      expect(m.headerScroll).toBeLessThanOrEqual(m.headerClient + 1)
      expect(m.over, `header children past viewport: ${JSON.stringify(m.over)}`).toEqual([])
      expect(m.docOverflow).toBeLessThanOrEqual(1)
      for (const c of m.controls) {
        expect(c.h, `control too small: ${JSON.stringify(c)}`).toBeGreaterThanOrEqual(40)
        expect(c.w, `control too narrow: ${JSON.stringify(c)}`).toBeGreaterThanOrEqual(40)
      }
      expect(m.changeH, 'mobile "Pick a different model" hit area').toBeGreaterThanOrEqual(40)
      if (m.dialog) {
        expect(m.dialog.left).toBeGreaterThanOrEqual(0)
        expect(m.dialog.right).toBeLessThanOrEqual(m.innerW)
      }
    } finally {
      await page.close()
    }
  }, 60_000)

  test('chat page tablet (768, touch) keeps controls at 40px', async () => {
    const page = await newPage('/zero-tvm.html', { waitForGate: false })
    try {
      await page.setViewport({ width: 768, height: 1024, deviceScaleFactor: 2, isMobile: true, hasTouch: true })
      await page.reload({ waitUntil: 'networkidle0', timeout: 30_000 })
      await page.waitForSelector('.app-header', { timeout: 20_000 })
      await sleep(800)
      const m = await page.evaluate(() => {
        const vis = (el: Element): boolean => {
          const s = getComputedStyle(el)
          const r = el.getBoundingClientRect()
          return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0
        }
        const header = document.querySelector<HTMLElement>('.app-header')!
        const targets = Array.from(document.querySelectorAll(
          '.app-header .back-link, .app-header .model-switch, .app-header .header-btn, .dm-change, .dm-chip, .dialog-btn',
        )).filter(vis).map((el) => ({
          cls: el.className.toString().slice(0, 24),
          w: Math.round(el.getBoundingClientRect().width),
          h: Math.round(el.getBoundingClientRect().height),
        }))
        return {
          innerW: innerWidth,
          headerRight: Math.round(header.getBoundingClientRect().right),
          headerScroll: header.scrollWidth,
          headerClient: header.clientWidth,
          docOverflow: document.documentElement.scrollWidth - innerWidth,
          coarse: matchMedia('(hover: none) and (pointer: coarse)').matches,
          targets,
        }
      })
      expect(m.coarse, 'tablet viewport did not match coarse pointer').toBe(true)
      expect(m.targets.length).toBeGreaterThanOrEqual(4)
      for (const t of m.targets) {
        expect(t.h, `tablet control under 40px: ${JSON.stringify(t)}`).toBeGreaterThanOrEqual(40)
        expect(t.w, `tablet control under 40px: ${JSON.stringify(t)}`).toBeGreaterThanOrEqual(40)
      }
      expect(m.headerRight).toBeLessThanOrEqual(m.innerW)
      expect(m.headerScroll).toBeLessThanOrEqual(m.headerClient + 1)
      expect(m.docOverflow).toBeLessThanOrEqual(1)
    } finally {
      await page.close()
    }
  }, 60_000)
})
