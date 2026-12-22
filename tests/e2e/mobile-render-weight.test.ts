/**
 * E2E — the phone rendering-weight guard.
 *
 * Feedback: the entrance was heavy on one user's phone. The page used to run
 * a 60fps DPR-2 raymarched WebGPU mascot, a box-reflect mirror pass, two
 * blur(30px) fog blobs drifting on infinite transforms, a full-screen
 * background-position dust animation, a rotating masked ring, timed motes,
 * a 2.6s blurred splash overlay, sticky backdrop-filter blurs and per-event
 * pointermove parallax — all decorative. On phones / touch devices the static
 * look stays, but those per-frame costs are dropped:
 *   - landing.css `@media (max-width: 900px), (hover: none) and (pointer: coarse)`
 *     sets backdrop-filter/filter/box-reflect/will-change off, stops ambient
 *     infinite animations (resting ring pulse, fog, dust, comet, motes,
 *     backring, ready glint) and hides the splash;
 *   - landing.ts skips the splash overlay, and does not attach pointer parallax
 *     on coarse pointers;
 *   - mascot.ts caps coarse pointers at DPR 1.5 / 30fps (mascotRenderProfile).
 *
 * The desktop assertions keep the visual experience from being flattened for
 * everyone by a phone fix. No model weights are touched.
 */

import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import type { Page } from 'puppeteer'
import { newPage, startHarness, stopHarness } from './harness.js'

beforeAll(async () => {
  await startHarness()
}, 60_000)

afterAll(async () => {
  await stopHarness()
})

async function ready(path: string): Promise<Page> {
  const page = await newPage(path)
  await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
  await new Promise((r) => setTimeout(r, 600))
  return page
}

describe('phone rendering weight stays bounded', () => {
  test('390x844 touch viewport drops heavy effects, splash, infinite motion and parallax', async () => {
    const page = await ready('/')
    try {
      await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 3, isMobile: true, hasTouch: true })
      await page.reload({ waitUntil: 'networkidle0' })
      await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
      await new Promise((r) => setTimeout(r, 600))

      const m = await page.evaluate(async () => {
        const cs = (sel: string, pseudo?: string) => {
          const el = document.querySelector(sel)
          if (!el) return null
          return getComputedStyle(el, pseudo ?? null)
        }
        const anims = document.getAnimations()
        const infinite = anims
          .filter((a) => a.playState === 'running'
            && (a.effect as KeyframeEffect | null)?.getComputedTiming?.().iterations === Infinity)
          .map((a) => (a as unknown as { animationName?: string }).animationName ?? '?')
        const art = document.querySelector<HTMLElement>('#models .mb-art')
        const fog = document.querySelector<HTMLElement>('.cs-fog')
        const root = document.querySelector<HTMLElement>('#models .cs-root')
        // Coarse pointers must not attach the pointermove parallax handler.
        root?.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 120, clientY: 240 }))
        await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())))
        const canvas = document.querySelector<HTMLCanvasElement>('#models .mb-mascot')
        const stride = canvas && canvas.clientWidth > 0 ? canvas.width / canvas.clientWidth : 0
        const nav = cs('.nav')
        const panel = cs('#models .mb-panel')
        const fogI = cs('.cs-fog i')
        const dust = cs('.cs-dust')
        const pedestalAfter = cs('#models .mb-pedestal', '::after')
        const mascot = cs('#models .mb-mascot')
        const mascotReflect = mascot
          ? ((mascot as unknown as Record<string, string>).webkitBoxReflect ?? null)
          : null
        return {
          media: {
            coarse: matchMedia('(pointer: coarse)').matches,
            fine: matchMedia('(pointer: fine)').matches,
            hover: matchMedia('(hover: hover)').matches,
          },
          splashPresent: Boolean(document.querySelector('.cs-splash')),
          navBackdrop: nav?.backdropFilter ?? null,
          panelBackdrop: panel?.backdropFilter ?? null,
          fogFilter: fogI?.filter ?? null,
          fogAnimation: fogI?.animationName ?? null,
          dustAnimation: dust?.animationName ?? null,
          fogWillChange: fog ? getComputedStyle(fog).willChange : null,
          dustWillChange: dust ? dust.willChange : null,
          artWillChange: art ? getComputedStyle(art).willChange : null,
          pedestalAnimation: pedestalAfter?.animationName ?? null,
          mascotReflect,
          infiniteAnimations: infinite,
          artInlineTransform: art?.style.transform ?? '',
          fogInlineTransform: fog?.style.transform ?? '',
          canvasStride: stride,
          hasWebGPU: 'gpu' in navigator,
        }
      })

      expect(m.media.coarse, 'touch viewport did not resolve as coarse pointer').toBe(true)
      expect(m.splashPresent, 'the splash overlay still mounts on a phone').toBe(false)
      expect(m.navBackdrop, 'sticky nav still runs backdrop-filter on a phone').toBe('none')
      expect(m.panelBackdrop, 'glass panel still runs backdrop-filter on a phone').toBe('none')
      expect(m.fogFilter, 'fog blobs still pay blur(30px) on a phone').toBe('none')
      expect(m.fogAnimation, 'fog blobs still drift on a phone').toBe('none')
      expect(m.dustAnimation, 'full-screen dust still animates on a phone').toBe('none')
      expect(m.fogWillChange, 'fog layer still forces a persistent compositor layer').toBe('auto')
      expect(m.dustWillChange, 'dust layer still forces a persistent compositor layer').toBe('auto')
      expect(m.artWillChange, 'stage art still forces a persistent compositor layer').toBe('auto')
      expect(m.pedestalAnimation, 'resting floor ring still pulses on a phone').toBe('none')
      expect(m.mascotReflect, 'mascot still draws a box-reflect mirror pass on a phone').toBe('none')
      expect(m.infiniteAnimations, 'infinite CSS animations still run on a phone').toEqual([])
      expect(m.artInlineTransform, 'pointermove attached phone parallax to .mb-art').toBe('')
      expect(m.fogInlineTransform, 'pointermove attached phone parallax to .cs-fog').toBe('')
      if (m.hasWebGPU && m.canvasStride > 0) {
        // Phone profile is DPR 1.5 even when devicePixelRatio is 3.
        expect(m.canvasStride).toBeLessThanOrEqual(1.55)
      }
    } finally {
      await page.close()
    }
  }, 60_000)

  test('desktop viewport keeps the atmospheric look and backdrop blurs', async () => {
    const page = await ready('/')
    try {
      await page.setViewport({ width: 1280, height: 900, deviceScaleFactor: 1, isMobile: false, hasTouch: false })
      await page.reload({ waitUntil: 'networkidle0' })
      await page.waitForSelector('#models .mb-art', { timeout: 20_000 })
      await new Promise((r) => setTimeout(r, 600))
      const m = await page.evaluate(() => {
        const cs = (sel: string) => {
          const el = document.querySelector(sel)
          return el ? getComputedStyle(el) : null
        }
        const nav = cs('.nav')
        const panel = cs('#models .mb-panel')
        const fogI = cs('.cs-fog i')
        return {
          coarse: matchMedia('(pointer: coarse)').matches,
          navBackdrop: nav?.backdropFilter ?? null,
          panelBackdrop: panel?.backdropFilter ?? null,
          fogFilter: fogI?.filter ?? null,
          fogAnimation: fogI?.animationName ?? null,
        }
      })
      expect(m.coarse).toBe(false)
      expect(m.navBackdrop).toBe('blur(10px)')
      expect(m.panelBackdrop).toBe('blur(4px)')
      expect(m.fogFilter).toBe('blur(30px)')
      expect(m.fogAnimation).toMatch(/^fog[AB]$/)
    } finally {
      await page.close()
    }
  }, 60_000)
})
