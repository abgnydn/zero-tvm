// docs.html QUICK START MUST MATCH THE REGISTRY'S ACTUAL DEFAULT.
//
// `zero-tvm.html` with no ?model= boots specForParam(null) — Qwen3.6-35B-A3B
// (~19.5 GB download, needs ~24 GB free RAM) — while an empty or unknown value
// falls back to Phi-3-mini (~2 GB). The Quick start used to say the first load
// downloads "~2 GB" and described only Phi-3, so a reader following it on the
// default page was ~17 GB and ~20 GB of RAM off the truth.
//
// These pin the Quick start text to the registry (sizes and names derived,
// not hard-coded here) and against the stale unconditional claim.
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { specForParam, modelBranding } from '../../src/zero-tvm/model-registry.ts'

const ROOT = join(import.meta.dirname, '../..')
const read = (rel: string) => readFileSync(join(ROOT, rel), 'utf8')
const docs = read('docs.html')
const quick = docs.slice(docs.indexOf('id="quickstart"'), docs.indexOf('id="how-it-works"'))
const sizeOf = (s: string) => s.match(/~[\d.]+ GB/)?.[0] ?? ''

describe('docs Quick start reflects the real default model', () => {
  it('names the default (absent ?model=) model with its real download size and RAM note', () => {
    const def = modelBranding(specForParam(null))
    expect(quick).toContain(def.name)
    expect(quick).toContain(sizeOf(def.sizeLabel))
    expect(def.ramNote ?? '').toContain('~24 GB free RAM')
    expect(quick).toContain('~24 GB free RAM')
  })

  it('names the empty/unknown fallback and the smallest first-run model with their sizes', () => {
    const fallback = modelBranding(specForParam(''))
    const small = modelBranding(specForParam('llama32'))
    expect(quick).toContain(fallback.name)
    expect(quick).toContain(sizeOf(fallback.sizeLabel))
    expect(quick).toContain(small.name)
    expect(quick).toContain(sizeOf(small.sizeLabel))
    expect(quick).toContain('?model=llama32')
  })

  it('no longer claims the first load is always ~2 GB', () => {
    expect(quick).not.toContain('First load downloads ~2 GB.')
    expect(quick).not.toMatch(/fresh from HuggingFace \(~2 GB\)/)
  })

  it('documents every model key the download-weights script accepts', () => {
    const script = read('scripts/download-weights.mjs')
    const block = script.match(/const MODELS = \{([\s\S]*?)\}/)?.[1] ?? ''
    const keys = [...block.matchAll(/^\s*([a-z0-9]+)\s*:/gm)].map((m) => m[1])
    expect(keys.length).toBeGreaterThan(0)
    for (const key of keys) expect(quick, `Quick start omits download-weights key ${key}`).toContain(key)
    expect(quick).toContain('--model phi3')
  })
})
