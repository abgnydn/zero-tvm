// Portable lock for scripts/mutation-gate.mjs (ZTVM-005).
//
// The gate rewrites src/ IN PLACE, so two concurrent runs corrupt each other
// and each sees a false red baseline. Its old serialization was `flock(1)`,
// which does not exist on Windows: the gate printed a warning and then ran
// UNLOCKED — the exact corruption the lock exists to prevent, on the machine
// this repo is developed on.
//
// mkdir with no recursive flag fails EEXIST iff the directory is already
// there, so creating the lock directory is an atomic test-and-set on every
// platform we run on. The winner writes owner.json inside it; a loser reads
// WHO holds it instead of guessing.
//
// Reclaiming a lock left by a CRASHED run only happens when the rule can be
// evaluated: SAME hostname AND owner pid provably gone (process.kill(pid, 0)
// throws ESRCH). A foreign hostname's pid means nothing on this machine, and
// a live pid is never reclaimed — both refuse with the holder's details. A
// directory with no readable owner.json proves neither, so it refuses too;
// the one exception is a plain FILE at the lock path — the pre-2026 flock(1)
// lockfile, which this module never creates and no live run of it holds.
//
// Reclaim RENAMES the stale lock aside before removing it. rm-then-mkdir
// would leave a window where the reclaimer deletes the NEXT owner's fresh
// lock and both runs believe they hold it; rename is atomic, so at most one
// process can take the path.
//
// No process.exit in this module: a refusal is DATA, and the caller decides
// what a refusal means. The gate exits; this never does.

import { lstatSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { createHash, randomBytes } from 'node:crypto'
import { hostname, tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

const OWNER = 'owner.json'

/** Where the lock lives. `ZTVM_GATE_LOCK_DIR` overrides everything so a test
 *  never contends on the real lock. Otherwise: inside `.git` when `.git` is a
 *  DIRECTORY, else a per-root name in the system temp dir — `.git` can be a
 *  FILE (a linked worktree points elsewhere), and locking next to it would
 *  then be locking a path two checkouts share. */
export function resolveGateLockDir(root) {
  const fromEnv = process.env.ZTVM_GATE_LOCK_DIR
  if (fromEnv) return fromEnv
  let gitIsDir = false
  try { gitIsDir = lstatSync(join(root, '.git')).isDirectory() } catch { /* no .git at all */ }
  if (gitIsDir) return join(root, '.git', 'mutation-gate.lock')
  const hash = createHash('sha256').update(root).digest('hex').slice(0, 16)
  return join(tmpdir(), `ztvm-mutation-gate-${hash}.lock`)
}

function readOwner(lockDir) {
  try {
    const o = JSON.parse(readFileSync(join(lockDir, OWNER), 'utf8'))
    return o && typeof o.pid === 'number' ? o : null
  } catch { return null }   // absent, unreadable, or not JSON: no owner to report
}

/** Is the owner pid still running? ESRCH is the one proof of death — and the
 *  only one this rule accepts. EPERM means the process EXISTS but is not ours
 *  to signal: alive. Every other error is treated as alive too, because a
 *  liveness check that cannot tell must refuse, never steal. */
function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false
  try { process.kill(pid, 0); return true }
  catch (e) { return e.code !== 'ESRCH' }
}

/** Take the lock, or return WHY it could not be taken.
 *
 *  `{ ok: true,  lockDir, token }` — this run owns it; pass `token` back to
 *                        releaseGateLock, which will not remove a lock that
 *                        has since been re-acquired by someone else.
 *  `{ ok: false, reason: 'held', lockDir, holder }` — a live (or
 *                        unprovable) holder; `holder` is the parsed
 *                        owner.json (`{pid, hostname, startedAt, ...}`) or
 *                        null when there is no readable one. */
export function acquireGateLock(lockDir) {
  mkdirSync(dirname(lockDir), { recursive: true })   // the PARENT, not the lock
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      mkdirSync(lockDir)                             // the atomic test-and-set
      const token = randomBytes(8).toString('hex')
      try {
        writeFileSync(join(lockDir, OWNER), JSON.stringify({
          pid: process.pid,
          hostname: hostname(),
          startedAt: new Date().toISOString(),
          token,
        }, null, 2))
      } catch (e) {
        rmSync(lockDir, { recursive: true, force: true })   // never leave an ownerless lock
        throw e
      }
      return { ok: true, lockDir, token }
    } catch (e) {
      if (e.code !== 'EEXIST') throw e
    }

    const holder = readOwner(lockDir)
    if (holder) {
      if (holder.hostname !== hostname()) {
        return { ok: false, reason: 'held', lockDir, holder }   // foreign host: its pid means nothing here
      }
      if (pidAlive(holder.pid)) {
        return { ok: false, reason: 'held', lockDir, holder }   // a live run holds it
      }
      // Stale by the rule: this host, owner pid gone. Take the path with an
      // atomic rename so no other reclaimer can delete our fresh lock.
      const aside = `${lockDir}.stale-${randomBytes(4).toString('hex')}`
      try {
        renameSync(lockDir, aside)
      } catch (e) {
        if (e.code === 'ENOENT') continue   // someone else reclaimed it first: re-race
        return { ok: false, reason: 'held', lockDir, holder }   // cannot reclaim: refuse, never steal
      }
      rmSync(aside, { recursive: true, force: true })
      continue
    }

    // No readable owner.json.
    let asFile = false
    try { asFile = lstatSync(lockDir).isFile() } catch { continue }   // vanished mid-check: re-race
    if (asFile) {
      // The old flock(1) lockfile: a plain file this module never creates and
      // never holds, so nothing live depends on it. A DIRECTORY with no
      // owner.json is different — a writer may be between mkdir and its owner
      // write, and staleness cannot be proven — so that one is refused.
      rmSync(lockDir, { force: true })
      continue
    }
    return { ok: false, reason: 'held', lockDir, holder: null }
  }
  return { ok: false, reason: 'held', lockDir, holder: readOwner(lockDir) }
}

/** Drop the lock THIS call founded. Returns false — and removes nothing —
 *  when the owner file is gone or names another token, because by then the
 *  lock has been reclaimed and re-acquired by someone else: deleting it would
 *  hand them an unlocked gate. */
export function releaseGateLock(lockDir, token) {
  const owner = readOwner(lockDir)
  if (!owner || owner.token !== token) return false
  rmSync(lockDir, { recursive: true, force: true })
  return true
}
