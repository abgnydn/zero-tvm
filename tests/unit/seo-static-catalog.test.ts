// The index is an interactive WebGPU scene, but crawlers and no-JS browsers
// need a real H1 and crawlable model links in raw HTML. The static entry is the
// no-JS fallback: landing.ts hides #static-entry once the scene renders.
// This test pins the raw HTML to the registry so the catalog cannot drift.

import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { SHIPPED_MODELS, modelBranding } from '../../src/zero-tvm/model-registry.ts'

const ROOT = join(import.meta.dirname, '../..')
const html = readFileSync(join(ROOT, 'index.html'), 'utf8')

function staticEntryBlock(source: string): string {
  const start = source.indexOf('id="static-entry"')
  const end = source.indexOf('id="model-browser"', start)
  expect(start, 'static-entry block missing').toBeGreaterThan(-1)
  expect(end, 'model-browser marker missing after static-entry').toBeGreaterThan(start)
  return source.slice(start, end)
}

describe('index static entry (no-JS/crawler fallback)', () => {
  it('exposes the product H1 in raw HTML', () => {
    expect(html).toContain('<h1>Run an LLM in your browser tab.</h1>')
    expect(html).toContain('id="static-entry"')
    expect(html).not.toMatch(/id="static-entry"[^>]*\bhidden\b/)
  })

  it('contains a crawlable link for every public chat model (registry is source)', () => {
    const block = staticEntryBlock(html)
    // Same public-surface rule as landing.ts/model-switcher: no pending,
    // no localWeightsOnly (weights not publicly hosted), no embedding-only.
    const expected = SHIPPED_MODELS.filter(({ spec }) => {
      const b = modelBranding(spec)
      return !b.pending && !spec.localWeightsOnly && !(spec.embeddingOnly && !spec.decisionOnly)
    })
    expect(expected.length).toBeGreaterThan(0)
    for (const { param, spec } of expected) {
      const b = modelBranding(spec)
      expect(block, `missing link for ${param} (${b.name})`).toContain(`href="zero-tvm.html?model=${param}"`)
      expect(block, `missing name for ${param}`).toContain(b.name)
      expect(block, `missing params for ${param}`).toContain(b.params)
    }
    // The catalog must not advertise local-only or embedding-only entries as public links.
    const excluded = SHIPPED_MODELS.filter(({ spec }) => spec.localWeightsOnly || (spec.embeddingOnly && !spec.decisionOnly))
    for (const { param } of excluded) {
      expect(block, `local-only/non-chat model must not be linked: ${param}`).not.toContain(`href="zero-tvm.html?model=${param}"`)
    }
  })

  it('keeps the static description factual and non-empty', () => {
    const block = staticEntryBlock(html)
    expect(block).toContain('browser LLM inference engine written in hand-written WGSL and TypeScript')
    expect(block).toContain('Weights download once, cache locally, and inference runs on your own GPU.')
  })
})
