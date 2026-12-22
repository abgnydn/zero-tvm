// scripts/gate-lock.mjs — the lock that replaced flock(1) (ZTVM-005).
//
// The mutation gate rewrites src/ IN PLACE, so two concurrent runs corrupt
// each other and each sees a false red baseline. Its old serialization went
// through `flock(1)`, which does not exist on Windows: the gate printed a
// warning and then ran UNLOCKED — the corruption the lock is for, on the
// machine this repo is developed on.
//
// WHY THE REFUSALS ARE THE TESTS HERE. A lock module that always returned
// ok:true would pass every "acquire succeeds" assertion and prevent nothing
// (VERIFICATION rule 0). So each case below puts a holder in the path —
// this process, a live child, a dead child's pid, a foreign hostname — and
// asserts the acquire REFUSES with the holder's identity, or reclaims only
// when the stale rule (same host, pid provably gone) actually holds.
//
// The integration case runs the real gate against a held lock and requires
// it to refuse BEFORE the baseline suite: a gate that reached `npm run` would
// mutate src/ while another run held the lock, which is the whole defect.

import { afterEach, describe, expect, it } from 'vitest'
import {
  existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync,
} from 'node:fs'
import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import { hostname, tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
// @ts-ignore — plain-JS ESM module; this test is its own consumer, not a typed API
import { acquireGateLock, releaseGateLock, resolveGateLockDir } from '../../scripts/gate-lock.mjs'

const ROOT = join(import.meta.dirname, '../..')
const ORIGINAL_LOCK_ENV = process.env.ZTVM_GATE_LOCK_DIR

/** Scratch parents, removed after each test. Each test builds its lock dir
 *  INSIDE one: acquireGateLock creates the lock directory itself, so a
 *  pre-made lock dir would read as "already held" before any test ran. */
const scratch: string[] = []
function scratchDir(): string {
  const d = mkdtempSync(join(tmpdir(), 'ztvm-lock-test-'))
  scratch.push(d)
  return d
}
const lockPath = (parent: string) => join(parent, 'mutation-gate.lock')

afterEach(() => {
  for (const d of scratch.splice(0)) rmSync(d, { recursive: true, force: true })
  if (ORIGINAL_LOCK_ENV === undefined) delete process.env.ZTVM_GATE_LOCK_DIR
  else process.env.ZTVM_GATE_LOCK_DIR = ORIGINAL_LOCK_ENV
})

describe('acquire / release', () => {
  it('round-trips: acquire writes an owner, release removes it, the path frees up', () => {
    const dir = lockPath(scratchDir())
    const a = acquireGateLock(dir)
    expect(a.ok, `fresh lock not acquired: ${JSON.stringify(a)}`).toBe(true)

    const owner = JSON.parse(readFileSync(join(dir, 'owner.json'), 'utf8'))
    expect(owner.pid, 'owner.json does not name the acquiring process').toBe(process.pid)
    expect(owner.hostname).toBe(hostname())
    expect(owner.startedAt).toMatch(/^\d{4}-\d{2}-\d{2}T/)
    expect(typeof owner.token).toBe('string')

    // A token from a DIFFERENT acquire must not remove this lock: releasing
    // someone else's lock hands them an unlocked gate.
    expect(releaseGateLock(dir, 'not-the-token')).toBe(false)
    expect(existsSync(dir), 'a wrong token removed a lock it did not found').toBe(true)

    expect(releaseGateLock(dir, a.token)).toBe(true)
    expect(existsSync(dir), 'release left the lock directory behind').toBe(false)

    // …and the path is acquirable again, proving release did not just mark it.
    const b = acquireGateLock(dir)
    expect(b.ok).toBe(true)
    expect(releaseGateLock(dir, b.token)).toBe(true)
  })

  it('refuses a second acquire while it is held, naming the holder', () => {
    const dir = lockPath(scratchDir())
    const first = acquireGateLock(dir)
    expect(first.ok).toBe(true)

    const second = acquireGateLock(dir)
    expect(second.ok, 'a second acquire SUCCEEDED while the lock was held — this is no lock at all')
      .toBe(false)
    expect(second.reason).toBe('held')
    expect(second.lockDir).toBe(dir)
    expect(second.holder?.pid).toBe(process.pid)
    expect(second.holder?.hostname).toBe(hostname())
    expect(second.holder?.startedAt).toMatch(/^\d{4}-\d{2}-\d{2}T/)

    expect(releaseGateLock(dir, first.token)).toBe(true)
  })

  it('refuses a lock whose owner pid is ALIVE but is not this process', () => {
    const dir = lockPath(scratchDir())
    mkdirSync(dir)
    const child: ChildProcess = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'])
    expect(typeof child.pid, 'could not spawn a live-pid fixture').toBe('number')
    writeFileSync(join(dir, 'owner.json'), JSON.stringify({
      pid: child.pid, hostname: hostname(), startedAt: new Date().toISOString(), token: 'live',
    }))
    try {
      const r = acquireGateLock(dir)
      expect(r.ok, 'an ACTIVE foreign pid was reclaimed').toBe(false)
      expect(r.holder?.pid).toBe(child.pid)
      expect(existsSync(dir), 'the live holder was removed despite the refusal').toBe(true)
    } finally {
      child.kill()
    }
  })

  it('reclaims a stale lock: same hostname, owner pid dead (ESRCH)', () => {
    const dir = lockPath(scratchDir())
    // A pid that really exited — and asserted dead below, because a reused pid
    // would make this fixture say "stale" about a live process.
    const dead = spawnSync(process.execPath, ['-e', 'process.exit(0)'])
    const deadPid = dead.pid as number
    expect(() => process.kill(deadPid, 0), 'fixture pid is not dead — cannot test staleness').toThrow()

    mkdirSync(dir)
    writeFileSync(join(dir, 'owner.json'), JSON.stringify({
      pid: deadPid, hostname: hostname(), startedAt: '2020-01-01T00:00:00.000Z', token: 'stale',
    }))

    const r = acquireGateLock(dir)
    expect(r.ok, `stale lock (dead pid ${deadPid}) was not reclaimed: ${JSON.stringify(r)}`).toBe(true)
    expect(r.token, 'reclaim kept the stale owner token').not.toBe('stale')
    const owner = JSON.parse(readFileSync(join(dir, 'owner.json'), 'utf8'))
    expect(owner.pid).toBe(process.pid)
    expect(releaseGateLock(dir, r.token)).toBe(true)
  })

  it('never reclaims a lock from ANOTHER hostname, alive or not', () => {
    // Its pid means nothing on this machine: the liveness rule cannot even be
    // evaluated, so the only safe answer is refusal with the holder's details.
    const dir = lockPath(scratchDir())
    mkdirSync(dir)
    writeFileSync(join(dir, 'owner.json'), JSON.stringify({
      pid: 1, hostname: 'some-other-host', startedAt: '2020-01-01T00:00:00.000Z', token: 'remote',
    }))
    const r = acquireGateLock(dir)
    expect(r.ok, 'a foreign-host lock was reclaimed by this host').toBe(false)
    expect(r.holder?.hostname).toBe('some-other-host')
    expect(existsSync(dir)).toBe(true)
  })
})

describe('resolveGateLockDir', () => {
  it('lets ZTVM_GATE_LOCK_DIR override the default, so tests never touch the real lock', () => {
    const override = join(scratchDir(), 'elsewhere')
    process.env.ZTVM_GATE_LOCK_DIR = override
    expect(resolveGateLockDir('/any/root')).toBe(override)
  })

  it('locks inside .git when .git is a directory', () => {
    const root = scratchDir()
    mkdirSync(join(root, '.git'))
    expect(resolveGateLockDir(root)).toBe(join(root, '.git', 'mutation-gate.lock'))
  })

  it('falls back to a per-root name in the system temp dir when .git is absent OR a file', () => {
    // `.git` as a FILE is a linked worktree: its real gitdir may be shared
    // with another checkout, so the lock must not live next to it.
    const noGit = scratchDir()
    const linked = scratchDir()
    writeFileSync(join(linked, '.git'), 'gitdir: /elsewhere/.git/worktrees/x')

    const a = resolveGateLockDir(noGit)
    const b = resolveGateLockDir(linked)
    for (const d of [a, b]) {
      expect(dirname(d)).toBe(tmpdir())
      expect(basename(d)).toMatch(/^ztvm-mutation-gate-[0-9a-f]{16}\.lock$/)
    }
    expect(a, 'two different roots resolved to the same lock').not.toBe(b)
  })
})

describe('the real gate refuses before touching anything when the lock is held', () => {
  it('exits non-zero, names the holder, and never reaches the baseline suite', () => {
    const dir = lockPath(scratchDir())
    const held = acquireGateLock(dir)
    expect(held.ok).toBe(true)

    const started = Date.now()
    const r = spawnSync(process.execPath, [join(ROOT, 'scripts/mutation-gate.mjs'), 'think-block'], {
      cwd: ROOT,
      encoding: 'utf8',
      timeout: 20_000,               // a run that reached `npm run` dies here, not in 5 minutes
      env: { ...process.env, ZTVM_GATE_LOCK_DIR: dir },
    })
    const elapsed = Date.now() - started
    expect(releaseGateLock(dir, held.token)).toBe(true)

    const out = `${r.stdout ?? ''}${r.stderr ?? ''}`
    expect(r.error, `gate did not exit on its own: ${r.error?.message}`).toBeUndefined()
    expect(r.status, `expected refusal exit 2, got ${r.status}\n${out}`).toBe(2)
    expect(out).toMatch(/holds the lock/)
    expect(out, 'refusal does not name the holder pid').toContain(String(process.pid))
    expect(out, 'refusal does not report when the lock was taken').toMatch(/started \d{4}-\d{2}-\d{2}T/)
    expect(out, 'refusal does not print the lock path').toContain(dir)
    expect(out, 'the gate reached its baseline suite — that runs npm and mutates nothing yet, '
      + 'but only after the lock, which is what this refusal must precede').not.toContain('baseline')
    expect(elapsed, `refusal took ${elapsed} ms — it ran the suite instead of refusing`).toBeLessThan(15_000)
  })
})
