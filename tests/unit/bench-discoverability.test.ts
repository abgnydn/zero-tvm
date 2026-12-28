// THE VERIFIED BENCHMARK EVIDENCE MUST BE REACHABLE FROM THE FRONT DOOR, AND
// THE PAGE MUST SAY HOW TO REPRODUCE THE SAME-WEIGHT PAIRS.
//
// The standalone /benchmarks page carries the corrected method, the verified
// pairs and the compatibility matrix. It shipped to the sitemap and docs
// topbar only — the landing page (nav, no-JS entry, footer) never linked it,
// and docs.html's "vs WebLLM" section pointed at BENCH.md on GitHub but not
// at the page. The page also told a visitor to `npm run dev` / `npm run check`
// without the command that actually produces the same-weight comparison
// (`npm run bench`), nor the non-same-bytes caveat for wllama.
//
// These pin the navigation and the reproducibility text; they are plain HTML
// assertions so they run headless.
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const ROOT = join(import.meta.dirname, '../..')
const read = (rel: string) => readFileSync(join(ROOT, rel), 'utf8')

function between(source: string, startNeedle: string, endNeedle: string): string {
  const start = source.indexOf(startNeedle)
  const end = source.indexOf(endNeedle, start + startNeedle.length)
  expect(start, `${startNeedle} missing`).toBeGreaterThan(-1)
  expect(end, `${endNeedle} missing after ${startNeedle}`).toBeGreaterThan(start)
  return source.slice(start, end)
}

describe('benchmark evidence is reachable from the landing page', () => {
  const index = read('index.html')

  it('nav links to benchmarks.html', () => {
    const nav = between(index, '<div class="nav-links">', '</nav>')
    expect(nav).toContain('href="benchmarks.html"')
  })

  it('the no-JS static entry links to benchmarks.html', () => {
    const block = between(index, 'id="static-entry"', 'id="model-browser"')
    expect(block).toContain('href="benchmarks.html"')
  })

  it('the footer links to benchmarks.html', () => {
    const footer = between(index, '<footer>', '</footer>')
    expect(footer).toContain('href="benchmarks.html"')
  })
})

describe('docs.html links the vs WebLLM section to the standalone page', () => {
  const docs = read('docs.html')

  it('sidebar Reference includes benchmarks.html', () => {
    const ref = between(docs, '<span class="sidebar-section-label">Reference</span>', '</aside>')
    expect(ref).toContain('href="benchmarks.html"')
  })

  it('the vs WebLLM section itself points at benchmarks.html', () => {
    const vs = between(docs, '<h2 id="vs-webllm">', '</main>')
    expect(vs).toContain('href="benchmarks.html"')
  })
})

describe('benchmarks.html tells a reader how to reproduce the same-weight pair', () => {
  const page = read('benchmarks.html')

  it('shows the same-weight commands and separates the non-same-bytes baseline', () => {
    expect(page).toContain('npm run bench')
    expect(page).toContain('BENCH_QUERY="?model=qwen3" npm run bench')
    expect(page).toContain('BENCH_QUERY="?model=qwen35" npm run bench')
    expect(page).toContain('BENCH_BASELINE=wllama npm run bench')
    expect(page).toMatch(/NOT same-bytes/)
  })

  it('links the bench harness README and BENCH.md reproduction section', () => {
    expect(page).toContain('blob/main/bench/README.md')
    expect(page).toContain('blob/main/BENCH.md#how-to-reproduce')
  })
})
