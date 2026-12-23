#!/usr/bin/env node
// DECOY-TEST — PAGING_PLAN §3.6: the only test that asks the pool for a chain
// it must refuse, plus the positive control that proves the refusal matters.
//
//   node scripts/decoy-test.mjs [llama32]
//
// Drives window.__decoyCheck (model-smoke.html) on one engine under the
// shipped-shaped variant set ({subgroups, matmul:tiled, splitK:8}):
//   1. prefill D (1000-token prefix), captureEntry + registerResidentEntry('D')
//   2. fresh from-zero forwardLogits(B) — B matches D except at ONE token deep
//      in the prefix (index 900) and adds a 4-token suffix — control logits
//   3. lookupResidentPrefix(B) must stop at the last full block BEFORE token
//      900 (56 blocks = 896 tokens, page-aligned); attachResidentPrefix(B)
//      attaches only that proven prefix; reuseForwardLogits(B) starts there
//      and must equal the fresh logits bit-for-bit (max|Δ| = 0)
//   4. TEETH: re-running B after deliberately serving D's columns under B's
//      prefix ids (forged ids = broken id proof) must DIFFER from the fresh
//      logits — a single changed token at 900 of 1000 produces a visible,
//      finite delta, so the pooled arm's exactness is not vacuous.
//   5. attach bumps the entry's last-attach tick (readResidentRegistry seam),
//      and the leave-one-token clamp: a prompt of exactly one block looks up
//      1 block but attaches nothing; one token more attaches that block.
// The overlap half (56 shared full pages at refcount 2, partials private) is
// pinned headlessly in tests/unit/resident-prefix-index.test.ts.

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'
const PREFIX_LEN = 1000
const CHANGED_AT = 900
const SUFFIX_LEN = 4

const dPrefix = Array.from({ length: PREFIX_LEN }, (_, i) => 1000 + ((i * 37 + 11) % 900))
const bPrefix = dPrefix.slice()
bPrefix[CHANGED_AT] = 1000 + (((bPrefix[CHANGED_AT] - 1000) + 317) % 900)
const suffix = Array.from({ length: SUFFIX_LEN }, (_, i) => 1000 + ((i * 53 + 401) % 900))
if (bPrefix[CHANGED_AT] === dPrefix[CHANGED_AT]) throw new Error('decoy setup: changed token equals D')

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(44)} ${detail}`)
  if (!ok) failed = true
}

const diff = (a, b) => {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return null
  let maxAbs = 0, sumAbs = 0, diffs = 0
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i])
    if (d !== 0) diffs++
    if (d > maxAbs) maxAbs = d
    sumAbs += d
  }
  return { maxAbs, meanAbs: sumAbs / a.length, diffs, n: a.length }
}

await startHarness()
try {
  const page = await newPage(`/model-smoke.html?model=${param}`)
  await page.waitForFunction(() => window.__phase === 'loaded' || window.__phase === 'error',
    { timeout: 8 * 60_000, polling: 1000 })
  if (await page.evaluate(() => window.__phase) === 'error') {
    throw new Error(await page.evaluate(() => window.__error))
  }
  const pageSize = await page.evaluate(() => window.__pageSize())
  const blocksBefore = Math.floor(CHANGED_AT / pageSize)
  const expectedTokens = blocksBefore * pageSize
  console.log(`spec ${param} | pageSize ${pageSize} | D ${PREFIX_LEN} tokens, B changed at ${CHANGED_AT}, suffix ${SUFFIX_LEN} | ` +
    `expected match ${blocksBefore} blocks = ${expectedTokens} tokens (< ${CHANGED_AT})\n`)

  const res = await page.evaluate(
    (d, b, s) => window.__decoyCheck(d, b, s, {}),
    dPrefix, bPrefix, suffix,
  )
  const ent = res.entry
  const expectedPages = Math.ceil(PREFIX_LEN / pageSize)
  check('entry shape',
    ent.tokens === PREFIX_LEN && ent.pages === expectedPages && ent.columns.length === expectedPages,
    `${ent.tokens} tokens, ${ent.pages} pages [${ent.columns[0]}..${ent.columns[ent.columns.length - 1]}]`)
  check('pool after register (entry owns its pages)',
    res.poolAfterRegister.mapped.length === 0 &&
    res.poolAfterRegister.counts.referenced === expectedPages &&
    res.poolAfterRegister.counts.free === res.spec.poolPages - expectedPages &&
    res.poolAfterRegister.pendingReleases === 0,
    `mapped 0, referenced ${res.poolAfterRegister.counts.referenced}/${expectedPages}, ` +
    `free ${res.poolAfterRegister.counts.free}, pending ${res.poolAfterRegister.pendingReleases}`)

  const regAfter = res.registryAfterRegister?.[0]
  const regAttach = res.registryAfterAttach?.[0]
  check('attachResidentPrefix touched the entry (last-attach LRU)',
    !!regAfter && !!regAttach && regAfter.id === 'D' && regAfter.lastUsed === regAfter.insertedAt &&
    regAttach.id === 'D' && regAttach.insertedAt === regAfter.insertedAt &&
    regAttach.lastUsed === regAfter.lastUsed + 1,
    regAfter && regAttach
      ? `lastUsed ${regAfter.lastUsed} -> ${regAttach.lastUsed} (insertedAt ${regAttach.insertedAt})`
      : 'missing registry snapshot')

  const look = res.lookup
  check('lookup stops BEFORE token 900',
    look.entryId === 'D' && look.blocks === blocksBefore && look.tokens === expectedTokens && look.tokens < CHANGED_AT,
    `entry ${look.entryId}, blocks ${look.blocks}, tokens ${look.tokens} (changed at ${CHANGED_AT})`)
  check('lookup reason + hashes',
    look.reason === 'unknown-block' && look.hashes === blocksBefore,
    `reason ${look.reason}, hashes ${look.hashes}`)
  check('lookup columns are the entry prefix',
    look.columns.length === blocksBefore &&
    look.columns.every((c, p) => c === ent.columns[p]),
    `[${look.columns[0]}..${look.columns[look.columns.length - 1]}] = entry cols 0..${blocksBefore - 1}`)

  const att = res.attached
  check('attachResidentPrefix attaches proven prefix',
    !!att && att.entryId === 'D' && att.blocks === blocksBefore && att.tokens === expectedTokens &&
    att.matched === expectedTokens && att.reason === 'unknown-block',
    att ? `entry ${att.entryId}, blocks ${att.blocks}, tokens ${att.tokens}, matched ${att.matched}` : 'null')
  check('GPU page table reflects attached columns',
    res.tableAttached.length === blocksBefore &&
    res.tableAttached.every((c, p) => c === look.columns[p]),
    `[${res.tableAttached[0]}..${res.tableAttached[res.tableAttached.length - 1]}]`)
  check('reuse starts at the matched boundary', res.reusedStartPos === expectedTokens,
    `startPos ${res.reusedStartPos} (expected ${expectedTokens})`)

  const pooledVsFresh = diff(res.fresh, res.pooled)
  check('pooled logits === fresh prefill (max|Δ| = 0)',
    pooledVsFresh !== null && pooledVsFresh.n > 0 && pooledVsFresh.maxAbs === 0 && pooledVsFresh.diffs === 0,
    pooledVsFresh ? `max|Δ| ${pooledVsFresh.maxAbs.toExponential(2)}  (${pooledVsFresh.diffs}/${pooledVsFresh.n} differ)` : 'length mismatch')

  const leakVsFresh = diff(res.fresh, res.leakedLogits)
  check('teeth: serving D past the divergence DIFFERS',
    leakVsFresh !== null && leakVsFresh.maxAbs > 0 && leakVsFresh.diffs > 0 && Number.isFinite(leakVsFresh.maxAbs),
    leakVsFresh ? `max|Δ| ${leakVsFresh.maxAbs.toExponential(2)}  mean|Δ| ${leakVsFresh.meanAbs.toExponential(2)}  ` +
      `(${leakVsFresh.diffs}/${leakVsFresh.n} differ), startPos ${res.leakedStartPos}` : 'length mismatch')
  check('teeth arm started past D prefix', res.leakedStartPos === PREFIX_LEN,
    `leaked startPos ${res.leakedStartPos} (forged absorbed length ${PREFIX_LEN})`)

  const clamp = res.clamp
  check('leave-one-token clamp: prompt on a full block attaches nothing',
    clamp && clamp.exactLookup.entryId === 'D' && clamp.exactLookup.blocks === 1 &&
    clamp.exactLookup.tokens === pageSize && clamp.exactLookup.reason === 'prompt-exhausted' &&
    clamp.exactAttach === null,
    clamp ? `lookup blocks ${clamp.exactLookup.blocks}/${clamp.exactLookup.tokens} ${clamp.exactLookup.reason}, attach ${clamp.exactAttach}` : 'missing')
  check('leave-one-token clamp: one extra token attaches 1 block',
    clamp && clamp.plusLookup.blocks === 1 && clamp.plusLookup.tokens === pageSize &&
    !!clamp.plusAttach && clamp.plusAttach.blocks === 1 && clamp.plusAttach.tokens === pageSize &&
    clamp.plusAttach.matched === pageSize,
    clamp && clamp.plusAttach
      ? `lookup blocks ${clamp.plusLookup.blocks}/${clamp.plusLookup.tokens}, attach blocks ${clamp.plusAttach.blocks}/${clamp.plusAttach.tokens}`
      : 'missing')

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: the pool refuses to serve past a one-token divergence at ${CHANGED_AT}/${PREFIX_LEN}; ` +
    'the attached page-aligned prefix reproduces the fresh prefill bit-for-bit; forcing the pool past the divergence changes the logits (teeth).')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
