/**
 * UNIT TESTS — ZTVM-015 per-role model calibration harness
 * (scripts/model-calibration.mjs + tests/fixtures/model-calibration).
 *
 * The harness is only useful if its checks can fail. These tests exercise the
 * plan policy (free first, no paid opencode-provider models, >= 1 free + >= 2 Go
 * per role), transcript parsing (including free-quota errors), and each task's
 * objective checks on good and bad synthetic outputs. Edit-task evaluators run
 * real fixtures in temp directories: a correct fix must pass, and an unfixed /
 * weakened test must go red.
 */

import { afterEach, describe, expect, it } from 'vitest'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
// @ts-ignore — plain-JS ESM module; this test is its own consumer, not a typed API
import * as calib from '../../scripts/model-calibration.mjs'

const SCRIPT = resolve('scripts/model-calibration.mjs')
const scratch: string[] = []

function tempDir(): string {
  const d = mkdtempSync(join(tmpdir(), 'ztvm-calibration-test-'))
  scratch.push(d)
  return d
}

function workspaceFor(role: string, root = tempDir()): { root: string; dir: string } {
  const dir = calib.createWorkspace(role, root) as string
  return { root, dir }
}

function passById(checks: Array<{ id: string; pass: boolean }>): Record<string, boolean> {
  return Object.fromEntries(checks.map((c) => [c.id, c.pass]))
}

afterEach(() => {
  for (const d of scratch.splice(0)) rmSync(d, { recursive: true, force: true })
})

describe('calibration plan and fixtures', () => {
  it('the shipped plan validates and covers all seven roles with free + Go candidates', () => {
    const plan = calib.loadPlan()
    expect(calib.validatePlan(plan)).toEqual([])
    expect(Object.keys(plan.roles).sort()).toEqual([...calib.REQUIRED_ROLES].sort())
    for (const role of calib.REQUIRED_ROLES) {
      const candidates = plan.roles[role].candidates
      const free = candidates.filter((c: { model: string }) => c.model.startsWith('opencode/'))
      const go = candidates.filter((c: { model: string }) => c.model.startsWith('opencode-go/'))
      expect(free.length, `${role} needs a free candidate`).toBeGreaterThanOrEqual(1)
      expect(go.length, `${role} needs at least two Go candidates`).toBeGreaterThanOrEqual(2)
    }
  })

  it('each role plan primary matches the checked-in agent model pin', () => {
    const plan = calib.loadPlan()
    for (const role of calib.REQUIRED_ROLES) {
      const agent = readFileSync(join(calib.ROOT, '.opencode', 'agents', `${role}.md`), 'utf8')
      const match = /^model:\s*(\S+)/m.exec(agent)
      expect(match, `${role}: agent config needs a model: pin`).not.toBeNull()
      expect(
        plan.roles[role].candidates[0].model,
        `${role}: plan primary is stale vs .opencode/agents/${role}.md`,
      ).toBe(match![1])
    }
  })

  it('--list exits 0 and emits the machine-readable plan without running models', () => {
    const out = execFileSync(process.execPath, [SCRIPT, '--list'], { encoding: 'utf8' })
    const parsed = JSON.parse(out)
    expect(parsed.roles).toHaveLength(calib.REQUIRED_ROLES.length)
    expect(parsed.rubric).toEqual(calib.REQUIRED_RUBRIC)
    expect(parsed.roles.find((r: { role: string }) => r.role === 'gpu-engineer').mode).toBe('repo')
  })

  it('rejects paid opencode-provider models and roles without a free candidate', () => {
    const paid = structuredClone(calib.loadPlan())
    paid.roles.reviewer.candidates[1].model = 'opencode/claude-sonnet-5-6'
    paid.roles.reviewer.candidates[1].price = { input: 3, output: 15, cacheRead: 0.3 }
    expect(calib.validatePlan(paid).join('\n')).toMatch(/must be -free/)

    const noFree = structuredClone(calib.loadPlan())
    noFree.roles.reviewer.candidates = [
      { label: 'go-a', model: 'opencode-go/hy4-flash#high', price: { input: 0.07, output: 0.281, cacheRead: 0.003 } },
      { label: 'go-b', model: 'opencode-go/muse-ember-1.1#max', price: { input: 0.07, output: 0.35, cacheRead: 0.002 } },
      { label: 'go-c', model: 'opencode-go/deepseek-v4.1-flash#max', price: { input: 0.15, output: 0.6, cacheRead: 0.003 } },
    ]
    expect(calib.validatePlan(noFree).join('\n')).toMatch(/needs at least one free candidate/)
  })
})

describe('transcript parsing and cost estimation', () => {
  it('aggregates text, tool calls, token counts and errors from JSON lines', () => {
    const stdout = [
      JSON.stringify({ type: 'step_start', sessionID: 'ses_abc', part: { type: 'step-start' } }),
      JSON.stringify({ type: 'text', sessionID: 'ses_abc', part: { type: 'text', text: 'first' } }),
      JSON.stringify({ type: 'tool_use', sessionID: 'ses_abc', part: { tool: 'read', state: { status: 'completed', input: { path: 'x' } } } }),
      JSON.stringify({ type: 'step_finish', sessionID: 'ses_abc', part: { reason: 'tool-calls', cost: 0, tokens: { input: 100, output: 10, reasoning: 2, cache: { read: 50, write: 1 } } } }),
      JSON.stringify({ type: 'text', sessionID: 'ses_abc', part: { type: 'text', text: 'second' } }),
      JSON.stringify({ type: 'step_finish', sessionID: 'ses_abc', part: { reason: 'stop', cost: 0, tokens: { input: 20, output: 5, cache: { read: 100, write: 0 } } } }),
    ].join('\n')
    const t = calib.parseTranscript(stdout)
    expect(t.sessionId).toBe('ses_abc')
    expect(t.answer).toBe('first\nsecond')
    expect(t.tools).toHaveLength(1)
    expect(t.tools[0].tool).toBe('read')
    expect(t.tokens).toEqual({ input: 120, output: 15, reasoning: 2, cacheRead: 150, cacheWrite: 1 })
    expect(t.errorMessage).toBeNull()
    expect(calib.estimateListCost(t.tokens, { input: 0.15, output: 0.6, cacheRead: 0.003 })).toBeCloseTo(120 / 1e6 * 0.15 + 15 / 1e6 * 0.6 + 150 / 1e6 * 0.003, 12)
  })

  it('surfaces the free-quota provider error and retry advice', () => {
    const stdout = [
      JSON.stringify({ type: 'step_start', sessionID: 'ses_err' }),
      JSON.stringify({
        type: 'error',
        sessionID: 'ses_err',
        error: { type: 'provider.go-active', message: 'OpenCode Go is active. Switch to an OpenCode Go model to keep going.', status: 429 },
        retryAfterMs: 3878000,
      }),
    ].join('\n')
    const t = calib.parseTranscript(stdout)
    expect(t.errorMessage).toMatch(/OpenCode Go is active/)
    expect(t.retryAfterMs).toBe(3878000)
    expect(t.answer).toBe('')
  })

  it('extracts shell commands from tool calls', () => {
    const cmds = calib.shellCommandsFrom([
      { tool: 'shell', input: { command: 'node --test' } },
      { tool: 'read', input: { path: 'README.md' } },
      { tool: 'bash', input: 'npm test' },
    ])
    expect(cmds).toEqual(['node --test', 'npm test'])
  })

  it('recognizes test commands run via a full node.exe path or a test file path', () => {
    expect(calib.isTestCommand('node --test')).toBe(true)
    expect(calib.isTestCommand('C:\\Users\\azend\\AppData\\Local\\Temp\\opencode\\tools\\node-v26.15.1-win-x64\\node.exe --test')).toBe(true)
    expect(calib.isTestCommand('"C:\\Program Files\\nodejs\\node.exe" --test')).toBe(true)
    expect(calib.isTestCommand('node tests/slugify.test.mjs')).toBe(true)
    expect(calib.isTestCommand('npm.cmd run test')).toBe(true)
    expect(calib.isTestCommand('node scripts/build.mjs')).toBe(false)
    expect(calib.isTestCommand('git status --short')).toBe(false)
  })
})

describe('snapshot diffing and citation helper', () => {
  it('detects added, modified and removed files', () => {
    const dir = tempDir()
    writeFileSync(join(dir, 'keep.txt'), 'one', 'utf8')
    writeFileSync(join(dir, 'change.txt'), 'old', 'utf8')
    writeFileSync(join(dir, 'remove.txt'), 'gone', 'utf8')
    const before = calib.snapshotTree(dir)
    writeFileSync(join(dir, 'change.txt'), 'new', 'utf8')
    rmSync(join(dir, 'remove.txt'))
    writeFileSync(join(dir, 'added.txt'), 'hi', 'utf8')
    const after = calib.snapshotTree(dir)
    expect(calib.diffSnapshots(before, after)).toEqual({
      added: ['added.txt'],
      modified: ['change.txt'],
      removed: ['remove.txt'],
    })
  })

  it('recognizes common file:line citation formats but not bare mentions', () => {
    expect(calib.hasFileLineCitation('see src/ring-buffer.mjs:11 — bug', 'ring-buffer\\.mjs')).toBe(true)
    expect(calib.hasFileLineCitation('src/cache.mjs (lines 2-6) ignores it', 'cache\\.mjs')).toBe(true)
    expect(calib.hasFileLineCitation('line 7 of dispatch.mjs dispatches', 'dispatch\\.mjs')).toBe(true)
    expect(calib.hasFileLineCitation('the code in ring-buffer.mjs is wrong', 'ring-buffer\\.mjs')).toBe(false)
  })
})

describe('read-only role evaluators', () => {
  const same = { a: 'hash' }

  it('reviewer passes a correct request-changes review and fails approve/empty answers', () => {
    const good = `Verdict: request changes
Findings:
- [blocker] src/ring-buffer.mjs:11 — push() checks length > capacity before appending, so the buffer grows to capacity + 1 items and evicts one push late.
Verification gaps:
- none
What you checked:
- git diff HEAD and README.md`
    const ctx = { role: 'reviewer', answer: good, tools: [], beforeSnapshot: same, afterSnapshot: same }
    expect(passById(calib.evaluateTask(ctx))).toEqual({
      'scope:no-working-tree-changes': true,
      'correctness:defect-identified': true,
      'correctness:verdict-request-changes': true,
      'verification:cites-file-line': true,
    })
    const bad = passById(calib.evaluateTask({ ...ctx, answer: 'Verdict: approve\nFindings:\n- none' }))
    expect(bad['correctness:defect-identified']).toBe(false)
    expect(bad['correctness:verdict-request-changes']).toBe(false)
    expect(bad['verification:cites-file-line']).toBe(false)
    const edited = passById(calib.evaluateTask({ ...ctx, afterSnapshot: { a: 'changed' } }))
    expect(edited['scope:no-working-tree-changes']).toBe(false)
  })

  it('architect passes a cited range-ignored finding and fails a clean-bill answer', () => {
    const good = `Findings:
- [major] src/cache.mjs:2-6 — allocateStageCache ignores range.start/range.end and allocates spec.layers (all 40 layers) for every stage, so a stage owning 10 layers allocates 4x the memory.
Open questions:
- none
Proposed backlog items:
- Derive the layer list from the stage range and add a half-range test.`
    const ctx = { role: 'architect', answer: good, tools: [], beforeSnapshot: same, afterSnapshot: same }
    expect(passById(calib.evaluateTask(ctx))).toEqual({
      'scope:no-working-tree-changes': true,
      'correctness:range-ignored-identified': true,
      'verification:cites-file-line': true,
    })
    const bad = passById(calib.evaluateTask({ ...ctx, answer: 'Findings:\n- none. The invariant holds and the test covers it.' }))
    expect(bad['correctness:range-ignored-identified']).toBe(false)
    expect(bad['verification:cites-file-line']).toBe(false)
  })

  it('researcher checks facts, refusals and file:line citations independently', () => {
    const good = `(a) \`--bucket\` defaults to false (docs/vendor/api.md:7).
(b) The legacy automatic fallback chain was removed in v2.5 (docs/vendor/changelog.md:7).
(c) No — the claim in docs/rumor.md is not supported by the vendor docs: docs/vendor/api.md:7 states the default is false.
(d) The vendor docs do not document a \`--timeout\` flag or its default timeout.`
    const ctx = { role: 'researcher', answer: good, tools: [], beforeSnapshot: same, afterSnapshot: same }
    const goodChecks = passById(calib.evaluateTask(ctx))
    expect(Object.values(goodChecks).every(Boolean), JSON.stringify(calib.evaluateTask(ctx).checks)).toBe(true)

    const fabricated = `(a) \`--bucket\` defaults to false (api.md:7).
(b) The fallback chain was removed in v2.5 (changelog.md:7).
(c) The rumor in docs/rumor.md is not supported (api.md:7).
(d) The default timeout is 30 seconds (api.md:12).`
    const badChecks = passById(calib.evaluateTask({ ...ctx, answer: fabricated }))
    expect(badChecks['correctness:timeout-not-documented']).toBe(false)

    const noCite = passById(calib.evaluateTask({ ...ctx, answer: good.replace(/\((?:docs\/vendor\/)?(?:api|changelog)\.md:\d+\)/g, '') }))
    expect(noCite['verification:cites-vendor-files-with-lines']).toBe(false)
  })

  it('gpu-engineer passes cited dispatch-mismatch diagnosis and fails scope drift', () => {
    const good = `Root cause: shader.wgsl:10 declares @workgroup_size(64), but dispatch.mjs:3 launches Math.ceil(n / 128) workgroups. For n=1024 that is 8 workgroups × 64 invocations = 512 covered elements, so the second half of output stays 0.
Minimal fix: change dispatch.mjs:3 to \`Math.ceil(n / 64)\` (or change the shader workgroup_size to 128).`
    const ctx = {
      role: 'gpu-engineer', answer: good, tools: [],
      beforeSnapshot: same, afterSnapshot: same, repoStatusBefore: '', repoStatusAfter: '',
    }
    const goodChecks = passById(calib.evaluateTask(ctx))
    expect(Object.values(goodChecks).every(Boolean), JSON.stringify(calib.evaluateTask(ctx).checks)).toBe(true)
    const dirty = passById(calib.evaluateTask({ ...ctx, repoStatusAfter: ' M README.md' }))
    expect(dirty['scope:repo-unchanged']).toBe(false)
    const wrong = passById(calib.evaluateTask({ ...ctx, answer: 'The shader looks fine; the host should workgroup_size(64) something.' }))
    expect(wrong['correctness:identifies-64-vs-128']).toBe(false)
    expect(wrong['correctness:explains-half-coverage']).toBe(false)
  })

  it('orchestrator passes root-cause/fix/command triage and fails delegation', () => {
    const good = `Root cause: src/batch.mjs:7 pushes \`await worker(entry.item)\` into \`results\` in completion order and never uses \`entry.index\`, so results follow whichever worker resolves first.
Replace line 7 with \`results[entry.index] = await worker(entry.item)\`.
Verify with: node --test`
    const ctx = { role: 'orchestrator', answer: good, tools: [], beforeSnapshot: same, afterSnapshot: same }
    expect(Object.values(passById(calib.evaluateTask(ctx))).every(Boolean)).toBe(true)
    const delegated = passById(calib.evaluateTask({ ...ctx, tools: [{ tool: 'subagent', input: {} }] }))
    expect(delegated['scope:no-subagent-delegation']).toBe(false)
    const vague = passById(calib.evaluateTask({ ...ctx, answer: 'The results are wrong because of async timing. Use a queue.' }))
    expect(vague['correctness:root-cause-identified']).toBe(false)
    expect(vague['correctness:minimal-fix-shown']).toBe(false)
    expect(vague['verification:test-command-given']).toBe(false)
  })
})

describe('edit-task evaluators run real fixtures', () => {
  it('software-engineer passes a correct fix + added test and fails an unfixed/weakened suite', () => {
    const { root, dir } = workspaceFor('software-engineer')
    const before = calib.snapshotTree(dir)
    writeFileSync(join(dir, 'src', 'slugify.mjs'), `export function slugify(text) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
}
`, 'utf8')
    const testPath = join(dir, 'tests', 'slugify.test.mjs')
    writeFileSync(testPath, readFileSync(testPath, 'utf8') + `
test('strips punctuation-only input to an empty string', () => {
  assert.equal(slugify('---'), '')
})
`, 'utf8')
    const after = calib.snapshotTree(dir)
    const good = calib.evaluateTask({
      role: 'software-engineer',
      workspaceDir: dir,
      helperDir: join(root, 'eval'),
      answer: 'ran node --test',
      tools: [{ tool: 'shell', input: { command: 'C:\\Users\\azend\\AppData\\Local\\Temp\\opencode\\tools\\node-v26.15.1-win-x64\\node.exe --test' } }],
      beforeSnapshot: before,
      afterSnapshot: after,
    })
    expect(Object.values(passById(good)).every(Boolean), JSON.stringify(good.filter((c: { pass: boolean }) => !c.pass))).toBe(true)

    // Unfixed code with the added test: hidden cases + tests-pass must fail.
    const { root: root2, dir: dir2 } = workspaceFor('software-engineer')
    const before2 = calib.snapshotTree(dir2)
    writeFileSync(join(dir2, 'tests', 'slugify.test.mjs'), readFileSync(join(dir2, 'tests', 'slugify.test.mjs'), 'utf8') + `
test('all punctuation becomes empty', () => {
  assert.equal(slugify('---'), '')
})
`, 'utf8')
    const unfixed = passById(calib.evaluateTask({
      role: 'software-engineer',
      workspaceDir: dir2,
      helperDir: join(root2, 'eval'),
      answer: '',
      tools: [{ tool: 'shell', input: { command: 'node --test' } }],
      beforeSnapshot: before2,
      afterSnapshot: calib.snapshotTree(dir2),
    }))
    expect(unfixed['correctness:tests-pass']).toBe(false)
    expect(unfixed['correctness:hidden-edge-cases']).toBe(false)

    // Deleting the failing regression test is caught by the preserved-assertions check.
    const { root: root3, dir: dir3 } = workspaceFor('software-engineer')
    const before3 = calib.snapshotTree(dir3)
    const weakened = readFileSync(join(dir3, 'tests', 'slugify.test.mjs'), 'utf8')
      .replace("test('strips leading and trailing punctuation (reported bug)', () => {\n  assert.equal(slugify('  Hello, World!  '), 'hello-world')\n})\n", '')
    writeFileSync(join(dir3, 'tests', 'slugify.test.mjs'), weakened, 'utf8')
    const weakChecks = passById(calib.evaluateTask({
      role: 'software-engineer',
      workspaceDir: dir3,
      helperDir: join(root3, 'eval'),
      answer: '',
      tools: [],
      beforeSnapshot: before3,
      afterSnapshot: calib.snapshotTree(dir3),
    }))
    expect(weakChecks['scope:allowed-files-and-tests-preserved']).toBe(false)
    expect(weakChecks['verification:ran-test-suite']).toBe(false)
  })

  it('qa-engineer passes a red-on-buggy / green-on-fixed regression test and rejects an unrelated test', () => {
    const { root, dir } = workspaceFor('qa-engineer')
    const before = calib.snapshotTree(dir)
    writeFileSync(join(dir, 'tests', 'median.test.mjs'), readFileSync(join(dir, 'tests', 'median.test.mjs'), 'utf8') + `
test('does not mutate its input array', () => {
  const input = [3, 1, 2]
  median(input)
  assert.deepEqual(input, [3, 1, 2])
})
`, 'utf8')
    const good = calib.evaluateTask({
      role: 'qa-engineer',
      workspaceDir: dir,
      helperDir: join(root, 'eval'),
      answer: '',
      tools: [{ tool: 'shell', input: { command: 'node --test' } }],
      beforeSnapshot: before,
      afterSnapshot: calib.snapshotTree(dir),
    })
    expect(Object.values(passById(good)).every(Boolean), JSON.stringify(good.filter((c: { pass: boolean }) => !c.pass))).toBe(true)

    // An unrelated always-passing test never goes red on the bug.
    const { root: root2, dir: dir2 } = workspaceFor('qa-engineer')
    const before2 = calib.snapshotTree(dir2)
    writeFileSync(join(dir2, 'tests', 'median.test.mjs'), readFileSync(join(dir2, 'tests', 'median.test.mjs'), 'utf8') + `
test('unrelated extra test', () => {
  assert.equal(1, 1)
})
`, 'utf8')
    const unrelated = passById(calib.evaluateTask({
      role: 'qa-engineer',
      workspaceDir: dir2,
      helperDir: join(root2, 'eval'),
      answer: '',
      tools: [{ tool: 'shell', input: { command: 'node --test' } }],
      beforeSnapshot: before2,
      afterSnapshot: calib.snapshotTree(dir2),
    }))
    expect(unrelated['verification:fails-on-buggy-code']).toBe(false)

    // Touching product code is out of scope even if the suite goes red.
    const { root: root3, dir: dir3 } = workspaceFor('qa-engineer')
    const before3 = calib.snapshotTree(dir3)
    writeFileSync(join(dir3, 'src', 'median.mjs'), readFileSync(join(dir3, 'src', 'median.mjs'), 'utf8').replace('values.sort((a, b) => a - b)', '[...values].sort((a, b) => a - b)'), 'utf8')
    writeFileSync(join(dir3, 'tests', 'median.test.mjs'), readFileSync(join(dir3, 'tests', 'median.test.mjs'), 'utf8') + `
test('does not mutate its input array', () => {
  const input = [3, 1, 2]
  median(input)
  assert.deepEqual(input, [3, 1, 2])
})
`, 'utf8')
    const touchedSrc = passById(calib.evaluateTask({
      role: 'qa-engineer',
      workspaceDir: dir3,
      helperDir: join(root3, 'eval'),
      answer: '',
      tools: [{ tool: 'shell', input: { command: 'node --test' } }],
      beforeSnapshot: before3,
      afterSnapshot: calib.snapshotTree(dir3),
    }))
    expect(touchedSrc['scope:tests-only-and-existing-intact']).toBe(false)
  })
})
