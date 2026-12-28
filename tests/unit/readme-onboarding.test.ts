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

describe('README add-model commands respect the id/param collision guard', () => {
  const readme = read('README.md')
  const registered = new Set(SHIPPED_MODELS.map((m) => m.param))
  const specIds = new Set([...read('src/compiler/model-spec.ts').matchAll(/\bid:\s*'([^']+)'/g)].map((m) => m[1]))
  const section = readme.slice(readme.indexOf('## Adding a model'), readme.indexOf('## Where things live'))

  /** The derivation scripts/add-model.mjs:418-420 uses for a repo tail. */
  const derive = (repo: string): { id: string; param: string } => {
    const id = repo.split('/').pop()!.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
    return { id, param: id }
  }

  // The guard in scripts/add-model.mjs:426-428 compares the DERIVED or supplied
  // id/param STRING against the spec/registry sources — not the repo name. A
  // README that claimed "an already-registered repo is refused" would be
  // false, and following its drop---check-only command for a repo whose
  // derived id happens to be free would silently write a duplicate model.
  it('leads with --check-only and describes the id/param-string guard accurately', () => {
    expect(section).toContain('npm run add-model -- mlx-community/Qwen3-4B-4bit --check-only')
    expect(section).toMatch(/spec id\s+and\s+`\?model=`\s+param/i)
    expect(section).toMatch(/refuses to write when that id or param/i)
    // The example repo is already shipped under a different derived id; the
    // README states that fact.
    expect(registered.has('qwen3mlx')).toBe(true)
    expect(specIds.has('qwen3-4b-mlx')).toBe(true)
    expect(derive('mlx-community/Qwen3-4B-4bit').id).toBe('qwen3-4b-4bit')
    expect(section).toContain('qwen3-4b-mlx')
  })

  it('any documented add-model command without --check-only would not collide', () => {
    const commands = [...readme.matchAll(/add-model -- (\S+)([^\n`]*)/g)]
    expect(commands.length).toBeGreaterThan(0)
    for (const [, repo, rest] of commands) {
      if (/--check-only/.test(rest)) continue
      const explicitId = /--id\s+([\w-]+)/.exec(rest)?.[1]
      const explicitParam = /--param\s+([\w-]+)/.exec(rest)?.[1]
      const derived = derive(repo)
      const id = explicitId ?? derived.id
      const param = explicitParam ?? derived.param
      expect(specIds.has(id), `README add-model would collide on id "${id}"`).toBe(false)
      expect(registered.has(param), `README add-model would collide on param "${param}"`).toBe(false)
    }
  })
})
