// A DEVELOPER COPY-PASTING THE README MUST HIT WORKING COMMANDS.
//
// Two onboarding defects existed in README.md:
//
//   1. "Quick start (developers)" never said where the dev server is
//      (http://localhost:5173), never said weights are fetched from Hugging
//      Face on first browser run, and pointed at CLAUDE.md — an agent
//      instruction file — for the weight-mirror commands.
//   2. "Adding a model" told the reader to run
//      `npm run add-model -- mlx-community/Qwen3-4B-4bit --param qwen3mlx`,
//      but that repo/param is ALREADY registered (qwen3-4b-mlx / qwen3mlx),
//      and scripts/add-model.mjs refuses an existing id/param with exit 1.
//
// These pin the fixed README against the real sources: package.json scripts,
// the download script's MODEL keys, and the shipped registry params.
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { SHIPPED_MODELS } from '../../src/zero-tvm/model-registry.ts'

const ROOT = join(import.meta.dirname, '../..')
const read = (rel: string) => readFileSync(join(ROOT, rel), 'utf8')

describe('README developer quick start', () => {
  const readme = read('README.md')

  it('names the dev URL, the check command and the smallest-model first run', () => {
    expect(readme).toContain('http://localhost:5173')
    expect(readme).toMatch(/## Quick start \(developers\)[\s\S]*?npm install[\s\S]*?npm run dev[\s\S]*?npm run check/)
    expect(readme).toContain('?model=llama32')
  })

  it('documents every model key the weight-mirror script accepts', () => {
    const script = read('scripts/download-weights.mjs')
    const block = script.match(/const MODELS = \{([\s\S]*?)\}/)?.[1] ?? ''
    const keys = [...block.matchAll(/^\s*([a-z0-9]+)\s*:/gm)].map((m) => m[1])
    expect(keys.length).toBeGreaterThan(0)
    for (const key of keys) {
      expect(readme, `README does not show download-weights --model ${key}`)
        .toContain(`node scripts/download-weights.mjs --model ${key}`)
    }
  })
})

describe('README commands exist in package.json', () => {
  it('every `npm run <script>` mentioned in README is a real script', () => {
    const readme = read('README.md')
    const scripts = JSON.parse(read('package.json')).scripts as Record<string, string>
    const mentioned = [...readme.matchAll(/npm run ([\w:-]+)/g)].map((m) => m[1])
    expect(mentioned.length).toBeGreaterThan(0)
    for (const name of new Set(mentioned)) {
      expect(scripts[name], `README mentions missing npm script "${name}"`).toBeTruthy()
    }
  })
})

describe('README add-model example respects the registry collision guard', () => {
  const readme = read('README.md')
  const registered = new Set(SHIPPED_MODELS.map((m) => m.param))
  const section = readme.slice(readme.indexOf('## Adding a model'), readme.indexOf('## Where things live'))

  it('shows the non-mutating check first and explains the collision guard', () => {
    expect(section).toContain('npm run add-model -- mlx-community/Qwen3-4B-4bit --check-only')
    expect(section).toMatch(/already registered|already exists|must be new/i)
  })

  it('never tells a reader to register an already-shipped param', () => {
    // Any documented `add-model -- <repo> --param <p>` must use a param that is
    // not already taken (scripts/add-model.mjs exits 1 on a collision).
    for (const m of readme.matchAll(/add-model -- \S+(?:[^\n`]*?--param\s+([\w-]+))?/g)) {
      if (m[1]) expect(registered.has(m[1]), `README example reuses shipped param "${m[1]}"`).toBe(false)
    }
    expect(section).not.toContain('--param qwen3mlx')
  })
})
