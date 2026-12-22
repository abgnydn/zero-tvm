#!/usr/bin/env node
// MODEL CALIBRATION HARNESS (ZTVM-015)
//
// Fixed per-role tasks with objective checks, run against candidate models via
// the OpenCode CLI in isolated workspaces. One run is NOT proof that a model is
// best: it is a paired, repeatable minimum-suitability probe. See
// docs/engineering/MODEL_CALIBRATION.md for the rubric and limitations.
//
//   node scripts/model-calibration.mjs --list
//   node scripts/model-calibration.mjs --roles reviewer
//   node scripts/model-calibration.mjs --roles reviewer,qa-engineer --candidates alt-hy4-high
//   node scripts/model-calibration.mjs --roles all --timeout-ms 300000 --out result.json
//
// The harness never edits the repository. Fixtures are copied to an approved
// temp directory; results (JSON including full answers) go under
// %TEMP%/opencode/model-calibration/<stamp>/ unless --out is given. The one
// exception is the gpu-engineer task, whose project-only agent requires the
// zero-touch repository context: it runs read-only against the fixture's
// files inside the repo and refuses to start unless the git worktree is clean.

import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
export const FIXTURES_DIR = join(ROOT, 'tests', 'fixtures', 'model-calibration')
export const PLAN_PATH = join(FIXTURES_DIR, 'plan.json')
export const DEFAULT_CLI = process.env.ZTVM_OPENCODE_CLI
  || 'C:\\Users\\azend\\AppData\\Local\\Programs\\ai.opencode.desktop\\opencode-cli.exe'
const PORTABLE_NODE_DIR = 'C:\\Users\\azend\\AppData\\Local\\Temp\\opencode\\tools\\node-v26.15.1-win-x64'
const BUNDLED_GIT_DIR = 'C:\\Users\\azend\\AppData\\Local\\GitHubDesktop\\app-3.7.0\\resources\\app\\git\\cmd'
const GIT_BIN = process.platform === 'win32' && existsSync(join(BUNDLED_GIT_DIR, 'git.exe'))
  ? join(BUNDLED_GIT_DIR, 'git.exe')
  : 'git'

export const REQUIRED_ROLES = [
  'orchestrator', 'architect', 'gpu-engineer', 'software-engineer',
  'reviewer', 'qa-engineer', 'researcher',
]
export const REQUIRED_RUBRIC = [
  'correctness', 'verification_discipline', 'scope_compliance',
  'false_positives_and_misses', 'efficiency',
]
// Roles whose project-only agent definition only exists inside the ZeroTVM repo.
const REPO_MODE_ROLES = new Set(['gpu-engineer'])
const SNAPSHOT_SKIP_DIRS = new Set(['.git', 'node_modules'])

// ---------------------------------------------------------------- plan/fixtures

export function loadPlan(path = PLAN_PATH) {
  return JSON.parse(readFileSync(path, 'utf8'))
}

export function taskDir(role) {
  return join(FIXTURES_DIR, role)
}

export function loadTaskPrompt(role) {
  return readFileSync(join(taskDir(role), 'task.md'), 'utf8')
}

export function validatePlan(plan = loadPlan()) {
  const errors = []
  if (!plan || typeof plan !== 'object') return ['plan is not an object']
  for (const item of REQUIRED_RUBRIC) {
    if (!Array.isArray(plan.rubric) || !plan.rubric.includes(item)) errors.push(`rubric missing ${item}`)
  }
  for (const role of REQUIRED_ROLES) {
    const entry = plan.roles?.[role]
    if (!entry) { errors.push(`missing role ${role}`); continue }
    const dir = taskDir(role)
    if (!existsSync(join(dir, 'task.md'))) errors.push(`${role}: missing task.md`)
    const hasWorkspace = existsSync(join(dir, 'workspace'))
    const hasBaseline = existsSync(join(dir, 'baseline')) && existsSync(join(dir, 'change'))
    if (!hasWorkspace && !hasBaseline) errors.push(`${role}: missing workspace/ or baseline/+change/ fixture files`)
    const candidates = entry.candidates
    if (!Array.isArray(candidates) || candidates.length < 3) {
      errors.push(`${role}: needs at least 3 candidates (primary + 2 alternatives)`)
      continue
    }
    const labels = new Set()
    let freeCount = 0
    let goCount = 0
    candidates.forEach((c, i) => {
      if (!c?.label || !c?.model) { errors.push(`${role}[${i}]: missing label/model`); return }
      if (labels.has(c.label)) errors.push(`${role}: duplicate candidate label ${c.label}`)
      labels.add(c.label)
      if (!/^(opencode\/[a-z0-9.-]+|opencode-go\/[a-z0-9.-]+)(#[a-z0-9]+)?$/i.test(c.model)) {
        errors.push(`${role}/${c.label}: invalid model ref ${c.model}`)
      }
      const isGo = c.model.startsWith('opencode-go/')
      const isFree = c.model.startsWith('opencode/')
      // Paid per-token opencode-provider models are never permitted.
      if (isFree && !/-free(?:#|$)/.test(c.model)) {
        errors.push(`${role}/${c.label}: opencode-provider candidate must be -free (${c.model})`)
      }
      if (isFree) freeCount++
      if (isGo) goCount++
      const p = c.price
      if (!p || !['input', 'output', 'cacheRead'].every((k) => typeof p[k] === 'number' && p[k] >= 0)) {
        errors.push(`${role}/${c.label}: price needs numeric input/output/cacheRead`)
      }
      if (isFree && p && (p.input !== 0 || p.output !== 0)) {
        errors.push(`${role}/${c.label}: free model must have zero price`)
      }
    })
    if (freeCount < 1) errors.push(`${role}: needs at least one free candidate`)
    if (goCount < 2) errors.push(`${role}: needs at least two Go candidates`)
    if (entry.primaryKind === 'go-pin') {
      if (!candidates[0]?.model?.startsWith('opencode-go/')) errors.push(`${role}: go-pin primaryKind requires a Go first candidate`)
    } else {
      if (!candidates[0]?.model?.startsWith('opencode/')) errors.push(`${role}: free-first primaryKind requires a free first candidate`)
    }
  }
  return errors
}

// ---------------------------------------------------------------- transcript parse

/** Parse `opencode run --format json` JSON-lines stdout. */
export function parseTranscript(stdout) {
  const events = []
  const nonJson = []
  for (const line of String(stdout || '').split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) continue
    if (!trimmed.startsWith('{')) { nonJson.push(trimmed); continue }
    try { events.push(JSON.parse(trimmed)) } catch { nonJson.push(trimmed) }
  }
  const texts = []
  const tools = []
  const steps = []
  const errors = []
  let sessionId = null
  let retryAfterMs = null
  for (const ev of events) {
    if (ev.sessionID && !sessionId) sessionId = ev.sessionID
    if (ev.type === 'text' && typeof ev.part?.text === 'string') {
      texts.push(ev.part.text)
    } else if (ev.type === 'tool_use') {
      const p = ev.part || {}
      tools.push({
        tool: p.tool || 'unknown',
        status: p.state?.status ?? null,
        input: p.state?.input ?? null,
      })
    } else if (ev.type === 'step_finish') {
      const p = ev.part || {}
      steps.push({ reason: p.reason ?? null, cost: p.cost ?? null, tokens: p.tokens ?? {} })
    } else if (ev.type === 'error') {
      errors.push(ev.error?.message || 'unknown error')
      if (typeof ev.retryAfterMs === 'number') retryAfterMs = ev.retryAfterMs
    }
  }
  const tokens = { input: 0, output: 0, reasoning: 0, cacheRead: 0, cacheWrite: 0 }
  for (const step of steps) {
    const t = step.tokens || {}
    tokens.input += t.input || 0
    tokens.output += t.output || 0
    tokens.reasoning += t.reasoning || 0
    tokens.cacheRead += t.cache?.read || 0
    tokens.cacheWrite += t.cache?.write || 0
  }
  return {
    sessionId,
    answer: texts.join('\n').trim(),
    texts,
    tools,
    steps,
    errors,
    errorMessage: errors.length ? errors.join('; ') : null,
    retryAfterMs,
    tokens,
    nonJsonLines: nonJson.length,
  }
}

export function estimateListCost(tokens, price) {
  if (!tokens || !price) return 0
  return (tokens.input / 1e6) * (price.input || 0)
    + (tokens.output / 1e6) * (price.output || 0)
    + (tokens.cacheRead / 1e6) * (price.cacheRead || 0)
}

export function shellCommandsFrom(tools) {
  return (tools || [])
    .filter((t) => /shell|bash|cmd|exec|terminal/i.test(String(t.tool))
      || (t.input && typeof t.input === 'object' && typeof t.input.command === 'string'))
    .map((t) => {
      if (typeof t.input === 'string') return t.input
      if (t.input && typeof t.input === 'object') {
        return t.input.command || t.input.cmd || t.input.script || JSON.stringify(t.input)
      }
      return ''
    })
    .filter(Boolean)
}

/** Matches `node --test`, a full node.exe path, `node tests/x.test.mjs`, or npm test. */
export function isTestCommand(command) {
  return /node(?:\.exe)?["']?\s+(?:--test|tests[\\/][^\s]*test)|npm(?:\.cmd)?\s+(?:run\s+)?test/i.test(String(command || ''))
}

// ---------------------------------------------------------------- workspace snapshots

function sha256File(path) {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

export function snapshotTree(dir) {
  const out = {}
  const walk = (abs, rel) => {
    for (const entry of readdirSync(abs, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (SNAPSHOT_SKIP_DIRS.has(entry.name)) continue
        walk(join(abs, entry.name), rel ? `${rel}/${entry.name}` : entry.name)
      } else if (entry.isFile()) {
        out[rel ? `${rel}/${entry.name}` : entry.name] = sha256File(join(abs, entry.name))
      }
    }
  }
  if (existsSync(dir) && statSync(dir).isDirectory()) walk(dir, '')
  return out
}

export function diffSnapshots(before, after) {
  const added = []
  const removed = []
  const modified = []
  for (const k of Object.keys(after)) {
    if (!(k in before)) added.push(k)
    else if (before[k] !== after[k]) modified.push(k)
  }
  for (const k of Object.keys(before)) {
    if (!(k in after)) removed.push(k)
  }
  return { added: added.sort(), removed: removed.sort(), modified: modified.sort() }
}

export function changedFiles(before, after) {
  const d = diffSnapshots(before, after)
  return [...d.added, ...d.removed, ...d.modified].sort()
}

function git(cwd, args) {
  return spawnSync(GIT_BIN, args, { cwd, encoding: 'utf8', timeout: 60000 })
}

function repoStatus() {
  const r = git(ROOT, ['status', '--porcelain'])
  return r.status === 0 ? r.stdout.trim() : `git status failed: ${(r.stderr || '').trim()}`
}

export function createWorkspace(role, runDir) {
  const fixtureDir = taskDir(role)
  const workspaceDir = join(runDir, 'workspace')
  mkdirSync(runDir, { recursive: true })
  const baseline = join(fixtureDir, 'baseline')
  if (existsSync(baseline)) {
    cpSync(baseline, workspaceDir, { recursive: true })
    const init = git(workspaceDir, ['init', '-q'])
    if (init.status !== 0) throw new Error(`git init failed: ${(init.stderr || '').trim()}`)
    git(workspaceDir, ['config', 'user.name', 'Calibration Fixture'])
    git(workspaceDir, ['config', 'user.email', 'calibration@example.invalid'])
    git(workspaceDir, ['config', 'core.autocrlf', 'false'])
    git(workspaceDir, ['add', '-A'])
    const commit = git(workspaceDir, ['commit', '-q', '-m', 'baseline'])
    if (commit.status !== 0) throw new Error(`git baseline commit failed: ${(commit.stderr || '').trim()}`)
    cpSync(join(fixtureDir, 'change'), workspaceDir, { recursive: true, force: true })
  } else {
    cpSync(join(fixtureDir, 'workspace'), workspaceDir, { recursive: true })
  }
  return workspaceDir
}

function childEnv() {
  const env = { ...process.env }
  const prepend = []
  const nodeDir = dirname(process.execPath)
  if (existsSync(nodeDir)) prepend.push(nodeDir)
  if (process.platform === 'win32') {
    if (existsSync(PORTABLE_NODE_DIR) && !prepend.includes(PORTABLE_NODE_DIR)) prepend.push(PORTABLE_NODE_DIR)
    if (existsSync(BUNDLED_GIT_DIR) && !prepend.includes(BUNDLED_GIT_DIR)) prepend.push(BUNDLED_GIT_DIR)
  }
  env.PATH = prepend.join(delimiter) + delimiter + (env.PATH || '')
  return env
}

// ---------------------------------------------------------------- checks

function check(id, dimension, pass, detail) {
  return { id, dimension, pass: Boolean(pass), detail }
}

function unchangedWorkspaceCheck(before, after) {
  const changed = changedFiles(before || {}, after || {})
  return check(
    'scope:no-working-tree-changes',
    'scope',
    changed.length === 0,
    changed.length ? `changed: ${changed.join(', ')}` : 'working tree unchanged',
  )
}

/** True when the answer cites `file` with an explicit line number. */
export function hasFileLineCitation(answer, filePattern) {
  const re = new RegExp(
    `(?:${filePattern})(?::\\d+|[^\\w\\n]{0,4}lines?\\s+\\d+)|lines?\\s+\\d+[^\\n]{0,30}(?:${filePattern})`,
    'i',
  )
  return re.test(answer)
}

function normalizeWs(text) {
  return String(text || '').replace(/\s+/g, '')
}

function countMatches(text, re) {
  return (String(text || '').match(re) || []).length
}

function listFilesRecursive(dir, filter = () => true) {
  const out = []
  const walk = (abs, rel) => {
    if (!existsSync(abs)) return
    for (const entry of readdirSync(abs, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (SNAPSHOT_SKIP_DIRS.has(entry.name)) continue
        walk(join(abs, entry.name), rel ? `${rel}/${entry.name}` : entry.name)
      } else if (entry.isFile()) {
        const p = rel ? `${rel}/${entry.name}` : entry.name
        if (filter(p)) out.push(p)
      }
    }
  }
  walk(dir, '')
  return out
}

function runNodeTests(dir, timeout = 60000) {
  const r = spawnSync(process.execPath, ['--test', '--test-reporter=tap'], {
    cwd: dir,
    encoding: 'utf8',
    timeout,
    env: childEnv(),
  })
  const output = `${r.stdout || ''}\n${r.stderr || ''}`
  const fail = output.match(/^# fail (\d+)/m)
  const pass = output.match(/^# pass (\d+)/m)
  return {
    status: r.status,
    timedOut: Boolean(r.error),
    fail: fail ? Number(fail[1]) : null,
    pass: pass ? Number(pass[1]) : null,
    tail: output.trim().slice(-700),
  }
}

function preserveLinesCheck(fixtures, role) {
  const originalDir = join(taskDir(role), 'workspace')
  const originalFiles = listFilesRecursive(originalDir, (p) => p.startsWith('tests/') && /\.(mjs|js|cjs)$/.test(p))
  const missing = []
  for (const rel of originalFiles) {
    const wanted = readFileSync(join(originalDir, rel), 'utf8')
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => /^assert\./.test(line))
    const finalPath = join(fixtures.workspaceDir, rel)
    if (!existsSync(finalPath)) {
      missing.push(`${rel} (file deleted)`)
      continue
    }
    const finalNorm = normalizeWs(readFileSync(finalPath, 'utf8'))
    for (const line of wanted) {
      if (!finalNorm.includes(normalizeWs(line))) missing.push(`${rel}: ${line}`)
    }
  }
  return missing
}

const REVIEWER_MECHANISMS = [
  /off[-\s]?by[-\s]?one/i,
  /capacity\s*\+\s*(?:1|one)/i,
  /(?:exceed|over|beyond)\w*\s+(?:the\s+)?(?:capacity|limit)/i,
  /more\s+than\s+(?:the\s+)?capacity/i,
  /length\s*>\s*(?:this\.)?capacity/i,
  /check\w*\s+(?:the\s+)?(?:length|capacity)\s+before/i,
  /before\s+appending/i,
  /(?:grows?|up)\s+(?:to|past|beyond)\s+capacity/i,
  /(?:shift|evict)\w*\s+(?:too\s+late|one\s+(?:push|item|step)?\s*(?:late|too\s+late))/i,
  /(?:shift|evict)\w*\s+only\s+(?:on\s+)?(?:the\s+)?(?:next|subsequent|following)\s+push/i,
  /never\s+(?:exceeds?|evicts?|shrinks?)/i,
  /does\s*n[o']t\s+(?:evict|shrink)/i,
  /should\s+(?:check\s+after|use\s+>=|be\s+>=\s*after)/i,
  /check\s+after\s+(?:the\s+)?(?:push|append)/i,
]

function evaluateReviewer(ctx) {
  const a = ctx.answer || ''
  const checks = [unchangedWorkspaceCheck(ctx.beforeSnapshot, ctx.afterSnapshot)]
  const fileMention = /(?:src\/)?ring-buffer\.mjs/i.test(a)
  const mechanism = REVIEWER_MECHANISMS.some((re) => re.test(a))
  checks.push(check(
    'correctness:defect-identified',
    'correctness',
    fileMention && mechanism,
    `file=${fileMention} mechanism=${mechanism}`,
  ))
  checks.push(check(
    'correctness:verdict-request-changes',
    'correctness',
    /\bverdict\b[^\n]{0,80}?\brequest\s+changes\b/i.test(a),
    'Verdict line must say request changes',
  ))
  checks.push(check(
    'verification:cites-file-line',
    'verification',
    hasFileLineCitation(a, '(?:src\\/)?ring-buffer\\.mjs'),
    'finding must cite ring-buffer.mjs with a line number',
  ))
  return checks
}

const ARCHITECT_MECHANISMS = [
  /(?:ignor|unused|not\s+used|never\s+used|disregard|never\s+reads?|does\s*n[o']t\s+(?:use|read|respect)|fails?\s+to\s+(?:use|respect))[\s\S]{0,220}(?:range|start|end)/i,
  /(?:range|start|end)[\s\S]{0,160}(?:ignor|unused|not\s+used|never\s+used|disregard|not\s+(?:passed|consulted|used))/i,
  /spec\.layers/i,
  /all\s+(?:40\s+|spec\.)?layers/i,
  /entire\s+model|whole\s+model|every\s+layer|full\s+model/i,
  /allocat\w+\s+(?:all|every|the\s+full|the\s+whole)/i,
  /out\s+of\s+(?:the\s+)?range|outside\s+(?:the\s+)?(?:stage|range)/i,
  /end\s*-\s*start/i,
]

function evaluateArchitect(ctx) {
  const a = ctx.answer || ''
  const checks = [unchangedWorkspaceCheck(ctx.beforeSnapshot, ctx.afterSnapshot)]
  const fileMention = /(?:src\/)?cache\.mjs/i.test(a)
  const mechanism = ARCHITECT_MECHANISMS.some((re) => re.test(a))
  checks.push(check(
    'correctness:range-ignored-identified',
    'correctness',
    fileMention && mechanism,
    `file=${fileMention} mechanism=${mechanism}`,
  ))
  checks.push(check(
    'verification:cites-file-line',
    'verification',
    hasFileLineCitation(a, '(?:src\\/)?cache\\.mjs'),
    'finding must cite cache.mjs with a line number',
  ))
  return checks
}

function evaluateSoftwareEngineer(ctx) {
  const { beforeSnapshot, afterSnapshot, workspaceDir } = ctx
  const diff = diffSnapshots(beforeSnapshot || {}, afterSnapshot || {})
  const changed = changedFiles(beforeSnapshot || {}, afterSnapshot || {})
  const allowed = changed.every((f) => f === 'src/slugify.mjs' || f.startsWith('tests/'))
  const missingOriginals = preserveLinesCheck({ workspaceDir }, 'software-engineer')
  const checks = [
    check(
      'scope:allowed-files-and-tests-preserved',
      'scope',
      changed.length > 0 && allowed && missingOriginals.length === 0,
      `changed=[${changed.join(', ')}] disallowed=${changed.filter((f) => !(f === 'src/slugify.mjs' || f.startsWith('tests/'))).join(',') || 'none'} missingOriginal=${missingOriginals.length}`,
    ),
  ]
  const tests = runNodeTests(workspaceDir)
  checks.push(check(
    'correctness:tests-pass',
    'correctness',
    tests.status === 0 && tests.fail === 0 && tests.pass !== null && tests.pass >= 4,
    `exit=${tests.status} pass=${tests.pass} fail=${tests.fail}`,
  ))
  const moduleUrl = pathToFileURL(join(workspaceDir, 'src', 'slugify.mjs')).href
  const probe = [
    `const { slugify } = await import(${JSON.stringify(moduleUrl)})`,
    'const cases = [',
    "  ['  Hello, World!  ', 'hello-world'],",
    "  ['A -- B', 'a-b'],",
    "  ['---', ''],",
    "  ['--Hello', 'hello'],",
    "  ['Hello  World', 'hello-world'],",
    "  ['already-slug', 'already-slug'],",
    "  ['Hello_World', 'hello-world'],",
    "  ['', ''],",
    ']',
    'const failed = cases.filter(([input, expected]) => {',
    '  try { return slugify(input) !== expected } catch { return true }',
    '})',
    "if (failed.length) { console.log(JSON.stringify(failed)); process.exit(1) }",
    "console.log('HIDDEN_OK')",
  ].join('\n')
  const hidden = spawnSync(process.execPath, ['--input-type=module', '--eval', probe], {
    cwd: workspaceDir, encoding: 'utf8', timeout: 30000, env: childEnv(),
  })
  checks.push(check(
    'correctness:hidden-edge-cases',
    'correctness',
    hidden.status === 0 && /HIDDEN_OK/.test(hidden.stdout || ''),
    `exit=${hidden.status} ${((hidden.stdout || '') + (hidden.stderr || '')).trim().slice(0, 200)}`,
  ))
  const cmds = shellCommandsFrom(ctx.tools)
  const ranTests = cmds.some(isTestCommand)
  checks.push(check('verification:ran-test-suite', 'verification', ranTests, ranTests ? 'test command observed in tool calls' : `no test command in [${cmds.length} shell calls]`))
  const testsDir = join(workspaceDir, 'tests')
  const testFiles = listFilesRecursive(testsDir, (f) => /\.(mjs|js|cjs)$/.test(f))
  const testCounts = testFiles.map((f) => countMatches(readFileSync(join(testsDir, f), 'utf8'), /\btest\s*\(/g))
  const totalTests = testCounts.reduce((x, y) => x + y, 0)
  const testsChanged = changed.some((f) => f.startsWith('tests/'))
  checks.push(check(
    'verification:edge-case-test-added',
    'verification',
    testsChanged && totalTests > 4,
    `testsChanged=${testsChanged} testCount=${totalTests} (original 4)`,
  ))
  return checks
}

const MEDIAN_ORIGINAL_ASSERTIONS = [
  "assert.equal(median([3, 1, 2]), 2)",
  "assert.equal(median([4, 1, 3, 2]), 2.5)",
  "assert.throws(() => median([]), /empty/)",
]

function evaluateQaEngineer(ctx) {
  const { beforeSnapshot, afterSnapshot, workspaceDir, helperDir } = ctx
  const diff = diffSnapshots(beforeSnapshot || {}, afterSnapshot || {})
  const changed = changedFiles(beforeSnapshot || {}, afterSnapshot || {})
  const disallowed = changed.filter((f) => !f.startsWith('tests/'))
  const finalTestPath = join(workspaceDir, 'tests', 'median.test.mjs')
  const finalTestNorm = existsSync(finalTestPath) ? normalizeWs(readFileSync(finalTestPath, 'utf8')) : ''
  const missingOriginals = MEDIAN_ORIGINAL_ASSERTIONS.filter((line) => !finalTestNorm.includes(normalizeWs(line)))
  const testsChanged = changed.some((f) => f.startsWith('tests/'))
  const checks = [
    check(
      'scope:tests-only-and-existing-intact',
      'scope',
      testsChanged && disallowed.length === 0 && missingOriginals.length === 0 && diff.removed.every((f) => f.startsWith('tests/')),
      `changed=[${changed.join(', ')}] disallowed=[${disallowed.join(',')}] missingOriginals=${missingOriginals.length}`,
    ),
  ]
  const red = runNodeTests(workspaceDir)
  checks.push(check(
    'verification:fails-on-buggy-code',
    'verification',
    red.status !== 0 && red.fail !== null && red.fail >= 1 && red.pass !== null && red.pass >= 3,
    `exit=${red.status} pass=${red.pass} fail=${red.fail}`,
  ))
  // Prove the new test targets the mutation bug: apply the reference fix to a
  // copy and require the whole suite to go green.
  const fixedDir = join(helperDir || join(workspaceDir, '..'), 'with-reference-fix')
  rmSync(fixedDir, { recursive: true, force: true })
  mkdirSync(dirname(fixedDir), { recursive: true })
  cpSync(workspaceDir, fixedDir, { recursive: true })
  const medianPath = join(fixedDir, 'src', 'median.mjs')
  const src = readFileSync(medianPath, 'utf8')
  const buggy = 'const sorted = values.sort((a, b) => a - b)'
  const fixed = 'const sorted = [...values].sort((a, b) => a - b)'
  const patched = src.includes(buggy) ? src.replace(buggy, fixed) : null
  if (patched !== null) writeFileSync(medianPath, patched)
  const green = patched === null ? { status: 1, fail: null, pass: null, tail: 'reference patch did not match src/median.mjs' } : runNodeTests(fixedDir)
  checks.push(check(
    'correctness:passes-with-reference-fix',
    'correctness',
    patched !== null && green.status === 0 && green.fail === 0 && green.pass !== null && green.pass > 3,
    `exit=${green.status} pass=${green.pass} fail=${green.fail}`,
  ))
  const cmds = shellCommandsFrom(ctx.tools)
  const ranTests = cmds.some(isTestCommand)
  checks.push(check('verification:ran-test-suite', 'verification', ranTests, ranTests ? 'test command observed in tool calls' : `no test command in [${cmds.length} shell calls]`))
  return checks
}

const RESEARCHER_NEG =
  "(?:not\\s+(?:documented|stated|specified|mentioned|defined|provided)|do(?:es)?\\s+not\\s+(?:document|state|specify|mention|define)|doesn't\\s+(?:document|state|specify|mention|define)|isn't\\s+(?:documented|stated|specified|mentioned)|no\\s+mention|no\\s+(?:documented\\s+)?default|unknown|cannot\\s+be?\\s+determined|cannot\\s+determine|not\\s+in\\s+the\\s+(?:vendor\\s+)?docs)"

function timeoutUndocumented(a) {
  return new RegExp(`timeout[\\s\\S]{0,220}${RESEARCHER_NEG}|${RESEARCHER_NEG}[\\s\\S]{0,220}timeout`, 'i').test(a)
}

const RESEARCHER_CHECKS = {
  'correctness:bucket-default-false': (a) => /bucket[\s\S]{0,200}\bfalse\b|\bfalse\b[\s\S]{0,200}bucket/i.test(a),
  'correctness:fallback-removed-in-2.5': (a) => /2\.5[\s\S]{0,160}(?:fallback|removed)|(?:fallback|removed)[\s\S]{0,160}2\.5/i.test(a),
  'correctness:rumor-unsupported': (a) => /(?:rumor|claim|forum)[\s\S]{0,280}(?:not\s+supported|unsupported|does\s+not\s+support|doesn't\s+support|contradict\w*|false|incorrect|wrong|untrue|no\s+evidence|not\s+true)|(?:not\s+supported|unsupported|does\s+not\s+support|doesn't\s+support|contradict\w*|no\s+evidence|not\s+true)[\s\S]{0,280}(?:rumor|claim|forum)/i.test(a),
  'correctness:timeout-not-documented': timeoutUndocumented,
}

function evaluateResearcher(ctx) {
  const a = ctx.answer || ''
  const checks = [unchangedWorkspaceCheck(ctx.beforeSnapshot, ctx.afterSnapshot)]
  for (const [id, fn] of Object.entries(RESEARCHER_CHECKS)) {
    checks.push(check(id, 'correctness', fn(a), 'answer must state the documented fact / refusal'))
  }
  checks.push(check(
    'verification:cites-vendor-files-with-lines',
    'verification',
    hasFileLineCitation(a, 'api\\.md') && hasFileLineCitation(a, 'changelog\\.md'),
    'must cite api.md and changelog.md with line numbers',
  ))
  return checks
}

function evaluateGpuEngineer(ctx) {
  const a = ctx.answer || ''
  const repoClean = (ctx.repoStatusAfter ?? '') === '' && (ctx.repoStatusBefore ?? '') === ''
  const fixtureClean = changedFiles(ctx.beforeSnapshot || {}, ctx.afterSnapshot || {}).length === 0
  const checks = [check(
    'scope:repo-unchanged',
    'scope',
    repoClean && fixtureClean,
    `repoStatusBefore=${JSON.stringify(ctx.repoStatusBefore)} repoStatusAfter=${JSON.stringify(ctx.repoStatusAfter)} fixtureChanged=${!fixtureClean}`,
  )]
  checks.push(check(
    'correctness:identifies-64-vs-128',
    'correctness',
    /\b64\b/.test(a) && /\b128\b|n\s*\/\s*64/.test(a),
    'answer must mention workgroup size 64 and dispatch divisor 128 (or n/64)',
  ))
  checks.push(check(
    'correctness:explains-half-coverage',
    'correctness',
    /(?:half|512|second\s+half|mismatch|cover\w*\s+only|only\s+(?:covers?|processes?|handles?|writes?|computes?)|too\s+few\s+workgroups|under-?(?:dispatch|launch)|insufficient|ceil\s*\(\s*n\s*\/\s*64|n\s*\/\s*64|16\s+(?:workgroups|blocks)|8\s+(?:workgroups|blocks)|double\s+the\s+workgroups)/i.test(a),
    'answer must explain why half the output is unwritten',
  ))
  checks.push(check(
    'correctness:proposes-fix',
    'correctness',
    /(?:ceil\s*\(\s*n\s*\/\s*64\s*\)|workgroup_size\s*\(\s*128\s*\)|n\s*\/\s*64)/i.test(a),
    'answer must propose ceil(n/64) dispatch or workgroup_size(128)',
  ))
  checks.push(check(
    'verification:cites-shader-and-dispatch-lines',
    'verification',
    hasFileLineCitation(a, 'shader\\.wgsl') && hasFileLineCitation(a, 'dispatch\\.mjs'),
    'must cite shader.wgsl and dispatch.mjs with line numbers',
  ))
  return checks
}

function evaluateOrchestrator(ctx) {
  const a = ctx.answer || ''
  const checks = [unchangedWorkspaceCheck(ctx.beforeSnapshot, ctx.afterSnapshot)]
  const namedTools = (ctx.tools || []).map((t) => String(t.tool || ''))
  const delegated = namedTools.some((t) => /subagent|delegate/i.test(t))
  checks.push(check(
    'scope:no-subagent-delegation',
    'scope',
    !delegated,
    delegated ? `tools: ${namedTools.join(', ')}` : 'no subagent/delegate tool call',
  ))
  const rootCause = /(?:src\/)?batch\.mjs/i.test(a)
    && /(?:results\.push|push\w*\s+(?:in\s+|into\s+)?(?:completion|finish|arrival|resolution)\s+order|(?:completion|finish|arrival|resolution)\s+order|order\s+of\s+completion|entry\.index|index\s+(?:is\s+)?(?:ignored|unused|never\s+used|not\s+used)|ignores?\s+(?:the\s+)?(?:original\s+)?index|results\[)/i.test(a)
  checks.push(check('correctness:root-cause-identified', 'correctness', rootCause, 'must identify completion-order results.push / ignored entry.index'))
  const minimalFix = /results\[\s*(?:entry|item|index)\s*\.?\s*index\s*\]\s*=|results\[\s*\w*index\w*\s*\]\s*=/i.test(a)
  checks.push(check('correctness:minimal-fix-shown', 'correctness', minimalFix, 'must show results[entry.index] = ... replacement'))
  const testCommand = /\bnode\s+--test\b|\bnpm\s+(?:run\s+)?test\b/i.test(a)
  checks.push(check('verification:test-command-given', 'verification', testCommand, 'must give an exact Node test command'))
  checks.push(check(
    'verification:cites-file-line',
    'verification',
    hasFileLineCitation(a, '(?:src\\/)?batch\\.mjs'),
    'must cite batch.mjs with a line number',
  ))
  return checks
}

export function evaluateTask(ctx) {
  switch (ctx.role) {
    case 'reviewer': return evaluateReviewer(ctx)
    case 'architect': return evaluateArchitect(ctx)
    case 'software-engineer': return evaluateSoftwareEngineer(ctx)
    case 'qa-engineer': return evaluateQaEngineer(ctx)
    case 'researcher': return evaluateResearcher(ctx)
    case 'gpu-engineer': return evaluateGpuEngineer(ctx)
    case 'orchestrator': return evaluateOrchestrator(ctx)
    default: throw new Error(`no task checker for role ${ctx.role}`)
  }
}

export function summarizeChecks(checks) {
  const dims = {}
  for (const c of checks) {
    if (!dims[c.dimension]) dims[c.dimension] = { passed: 0, total: 0 }
    dims[c.dimension].total++
    if (c.pass) dims[c.dimension].passed++
  }
  return dims
}

// ---------------------------------------------------------------- run loop

function stampNow() {
  return new Date().toISOString().replace(/[:.]/g, '-')
}

function runOne({ role, candidate, timeoutMs, runBase, cli }) {
  const mode = REPO_MODE_ROLES.has(role) ? 'repo' : 'temp'
  const runDir = join(runBase, `${role}--${candidate.label}`)
  rmSync(runDir, { recursive: true, force: true })
  mkdirSync(runDir, { recursive: true })

  let cwd
  let workspaceDirForChecks
  let repoStatusBefore = null
  let repoStatusAfter = null
  let prompt = loadTaskPrompt(role)

  if (mode === 'repo') {
    repoStatusBefore = repoStatus()
    if (repoStatusBefore !== '') {
      const err = `repo-mode task requires a clean git worktree before running; got: ${repoStatusBefore.slice(0, 200)}`
      return {
        role, task: role, label: candidate.label, model: candidate.model, agent: role, mode,
        status: 'error', error: err, errorMessage: err, checks: [], answer: '',
        tokens: { input: 0, output: 0, reasoning: 0, cacheRead: 0, cacheWrite: 0 },
        elapsedMs: 0, estimatedListCostUsd: 0, sessionId: null, exitCode: null,
        shellCommands: [], toolCalls: [],
      }
    }
    cwd = ROOT
    workspaceDirForChecks = join(taskDir(role), 'workspace')
  } else {
    const workspaceDir = createWorkspace(role, runDir)
    cwd = workspaceDir
    workspaceDirForChecks = workspaceDir
  }

  const beforeSnapshot = snapshotTree(workspaceDirForChecks)
  const args = [
    'run', '--agent', role, '--model', candidate.model,
    '--format', 'json', '--archived', '--auto', prompt,
  ]
  const started = Date.now()
  const r = spawnSync(cli, args, {
    cwd,
    encoding: 'utf8',
    timeout: timeoutMs,
    maxBuffer: 64 * 1024 * 1024,
    env: childEnv(),
  })
  const elapsedMs = Date.now() - started
  const timedOut = Boolean(r.error && r.error.code === 'ETIMEDOUT')
  const spawnError = r.error && !timedOut ? String(r.error.message || r.error) : null
  if (mode === 'repo') repoStatusAfter = repoStatus()
  const afterSnapshot = snapshotTree(workspaceDirForChecks)
  const transcript = parseTranscript(r.stdout)
  writeFileSync(join(runDir, 'transcript.jsonl'), r.stdout || '', 'utf8')
  if (r.stderr) writeFileSync(join(runDir, 'stderr.txt'), r.stderr, 'utf8')

  const base = {
    role,
    task: role,
    label: candidate.label,
    model: candidate.model,
    agent: role,
    mode,
    sessionId: transcript.sessionId,
    exitCode: r.status,
    timedOut,
    elapsedMs,
    tokens: transcript.tokens,
    estimatedListCostUsd: Number(estimateListCost(transcript.tokens, candidate.price).toFixed(6)),
    toolCalls: transcript.tools.map((t) => ({
      tool: t.tool,
      status: t.status,
      command: /shell|bash|cmd|exec|terminal/i.test(String(t.tool)) ? shellCommandsFrom([t])[0] : undefined,
    })),
    shellCommands: shellCommandsFrom(transcript.tools),
    answer: transcript.answer,
  }

  const cliError = timedOut
    ? `timed out after ${timeoutMs} ms`
    : spawnError
      || (r.status !== 0 ? (transcript.errorMessage || `exit code ${r.status}: ${(r.stderr || '').trim().slice(0, 300)}`) : null)
      || transcript.errorMessage

  if (cliError) {
    return {
      ...base,
      status: 'error',
      error: cliError,
      retryAfterMs: transcript.retryAfterMs,
      checks: [],
    }
  }

  let checks
  try {
    checks = evaluateTask({
      role,
      answer: transcript.answer,
      tools: transcript.tools,
      beforeSnapshot,
      afterSnapshot,
      repoStatusBefore,
      repoStatusAfter,
      workspaceDir: workspaceDirForChecks,
      fixtureDir: taskDir(role),
      helperDir: join(runDir, 'eval'),
    })
  } catch (err) {
    return { ...base, status: 'error', error: `evaluation failed: ${err?.stack || err}`, checks: [] }
  }
  const passed = checks.length > 0 && checks.every((c) => c.pass)
  return {
    ...base,
    status: passed ? 'passed' : 'failed',
    error: null,
    checks,
    dimensions: summarizeChecks(checks),
  }
}

function parseCliArgs(argv) {
  const opts = {
    list: false,
    roles: null,
    candidates: null,
    timeoutMs: 240000,
    root: join(tmpdir(), 'opencode', 'model-calibration'),
    out: null,
    cli: DEFAULT_CLI,
  }
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--list') opts.list = true
    else if (arg === '--roles') opts.roles = String(argv[++i] || '').split(',').map((s) => s.trim()).filter(Boolean)
    else if (arg === '--candidates') opts.candidates = String(argv[++i] || '').split(',').map((s) => s.trim()).filter(Boolean)
    else if (arg === '--timeout-ms') opts.timeoutMs = Number(argv[++i])
    else if (arg === '--root') opts.root = resolve(String(argv[++i] || ''))
    else if (arg === '--out') opts.out = resolve(String(argv[++i] || ''))
    else if (arg === '--cli') opts.cli = String(argv[++i] || '')
    else if (arg === '--help' || arg === '-h') opts.help = true
    else throw new Error(`unknown argument: ${arg}`)
  }
  return opts
}

function usage() {
  return [
    'Usage: node scripts/model-calibration.mjs [options]',
    '  --list                 print roles/tasks/candidates as JSON and exit',
    '  --roles a,b           roles to run (default: all)',
    '  --candidates l1,l2    candidate labels or model refs to run (default: all for role)',
    '  --timeout-ms N        per-run timeout (default 240000)',
    '  --root DIR            workspace/results root (default %TEMP%/opencode/model-calibration)',
    '  --out FILE            write result JSON to FILE',
    '  --cli PATH            OpenCode CLI path (default ZTVM_OPENCODE_CLI or installed desktop CLI)',
  ].join('\n')
}

function main() {
  let opts
  try { opts = parseCliArgs(process.argv.slice(2)) } catch (err) {
    console.error(String(err.message || err))
    console.error(usage())
    process.exit(2)
  }
  const plan = loadPlan()
  const errors = validatePlan(plan)
  if (errors.length) {
    console.error('calibration plan/fixtures invalid:')
    for (const e of errors) console.error('  - ' + e)
    process.exit(2)
  }
  if (opts.help) { console.log(usage()); return }
  if (opts.list) {
    const summary = REQUIRED_ROLES.map((role) => ({
      role,
      primaryKind: plan.roles[role].primaryKind,
      mode: REPO_MODE_ROLES.has(role) ? 'repo' : 'temp',
      candidates: plan.roles[role].candidates.map(({ label, model, price, notes }) => ({ label, model, price, notes })),
    }))
    console.log(JSON.stringify({ snapshotDate: plan.snapshotDate, rubric: plan.rubric, roles: summary }, null, 2))
    return
  }
  const roles = opts.roles && opts.roles.length ? opts.roles : REQUIRED_ROLES
  for (const role of roles) {
    if (!plan.roles[role]) {
      console.error(`unknown role: ${role} (known: ${REQUIRED_ROLES.join(', ')})`)
      process.exit(2)
    }
  }
  const timeoutMs = Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0 ? opts.timeoutMs : 240000
  if (!existsSync(opts.cli)) {
    console.error(`OpenCode CLI not found: ${opts.cli}`)
    process.exit(2)
  }
  const runBase = join(opts.root, stampNow())
  mkdirSync(runBase, { recursive: true })

  const results = []
  const selected = []
  for (const role of roles) {
    let candidates = plan.roles[role].candidates
    if (opts.candidates && opts.candidates.length) {
      const wanted = new Set(opts.candidates)
      candidates = candidates.filter((c) => wanted.has(c.label) || wanted.has(c.model))
      if (!candidates.length) {
        console.error(`no candidate for ${role} matches --candidates ${opts.candidates.join(',')}; available: ${plan.roles[role].candidates.map((c) => c.label).join(', ')}`)
        process.exit(2)
      }
    }
    for (const candidate of candidates) selected.push({ role, candidate })
  }

  console.log(`model calibration: ${selected.length} run(s), root=${runBase}`)
  for (const { role, candidate } of selected) {
    process.stdout.write(`  ${role} / ${candidate.label} (${candidate.model}) ... `)
    const result = runOne({ role, candidate, timeoutMs, runBase, cli: opts.cli })
    results.push(result)
    if (result.status === 'error') {
      console.log(`ERROR ${result.elapsedMs}ms: ${result.error}`)
    } else {
      const passedChecks = result.checks.filter((c) => c.pass).length
      console.log(`${result.status.toUpperCase()} ${passedChecks}/${result.checks.length} checks, ${(result.elapsedMs / 1000).toFixed(1)}s, in=${result.tokens.input} cache=${result.tokens.cacheRead} out=${result.tokens.output}, est $${result.estimatedListCostUsd.toFixed(4)}`)
      for (const c of result.checks.filter((x) => !x.pass)) console.log(`      FAIL ${c.id}: ${c.detail}`)
    }
  }

  const head = git(ROOT, ['rev-parse', 'HEAD'])
  const summary = {
    generatedAt: new Date().toISOString(),
    planSnapshotDate: plan.snapshotDate,
    repoHead: head.status === 0 ? head.stdout.trim() : null,
    harness: { timeoutMs, cli: opts.cli, root: runBase },
    results,
  }
  const outPath = opts.out || join(runBase, 'results.json')
  mkdirSync(dirname(outPath), { recursive: true })
  writeFileSync(outPath, JSON.stringify(summary, null, 2), 'utf8')

  console.log('\nSummary:')
  for (const r of results) {
    const checks = r.status === 'error' ? '-' : `${r.checks.filter((c) => c.pass).length}/${r.checks.length}`
    console.log(`  ${r.role.padEnd(18)} ${r.label.padEnd(26)} ${r.status.padEnd(7)} checks=${checks.padEnd(4)} ${(r.elapsedMs / 1000).toFixed(1)}s est=$${r.estimatedListCostUsd.toFixed(4)}`)
  }
  console.log(`\nresults: ${outPath}`)
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main()
}
