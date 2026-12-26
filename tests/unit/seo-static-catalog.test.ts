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
    const h1s = html.match(/<h1\b[^>]*>[\s\S]*?<\/h1>/gi) ?? []
    expect(h1s).toHaveLength(1)
    expect(h1s[0]).toContain('Run an LLM in your browser tab.')
    expect(html).toContain('id="static-entry"')
    expect(html).not.toMatch(/id="static-entry"[^>]*\bhidden\b/)
  })

  it('contains an exact crawlable link per public chat model (registry is source)', () => {
    const block = staticEntryBlock(html)
    // Same public-surface rule as landing.ts/model-switcher: no pending,
    // no localWeightsOnly (weights not publicly hosted), no embedding-only.
    const expected = SHIPPED_MODELS.filter(({ spec }) => {
      const b = modelBranding(spec)
      return !b.pending && !spec.localWeightsOnly && !(spec.embeddingOnly && !spec.decisionOnly)
    })
    expect(expected.length).toBeGreaterThan(0)

    const links = [...block.matchAll(/<li><a href="(zero-tvm\.html\?model=[^"]*)">([^<]+)<\/a><\/li>/g)]
      .map((m) => ({ href: m[1], label: m[2] }))
    const expectedLinks = expected.map(({ param, spec }) => {
      const b = modelBranding(spec)
      return { href: `zero-tvm.html?model=${param}`, label: `${b.name} — ${b.params}` }
    })
    expect(links).toEqual(expectedLinks)

    // No extra model= links of any kind inside the block.
    const allModelHrefs = [...block.matchAll(/href="(zero-tvm\.html\?model=[^"]*)"/g)].map((m) => m[1])
    expect(allModelHrefs).toEqual(expectedLinks.map((l) => l.href))
  })

  it('keeps the static description factual and non-empty', () => {
    const block = staticEntryBlock(html)
    expect(block).toContain('browser LLM inference engine written in hand-written WGSL and TypeScript')
    expect(block).toContain('Weights download once, cache locally, and inference runs on your own GPU.')
  })
})
