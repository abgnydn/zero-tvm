#!/usr/bin/env node
// SHARE-ENTRY-TEST — PAGING_PLAN §3.8: capture a sequence while attached and
// register the child entry sharing its parent's prefix columns.
//
//   node scripts/share-entry-test.mjs [llama32]
//
// Drives window.__shareCheck (model-smoke.html) on llama32 (pageSize 16,
// chunkedPrefill off):
//   1. E1 = capture(forwardLogits(prefix 64 tokens = 4 pages)); register 'E1'
//   2. attachResidentPrefix(prefix + 33-token suffixA = 97 tokens) → E1 4
//      blocks / 64 tokens; generatePipelined(4)
//   3. captureEntry() WHILE ATTACHED → child E2 (shared prefix columns 0..3 +
//      private suffix pages), register 'E2'; shared columns hold refs 2 (E1 +
//      E2), private refs 1, pooled; engine empty
//   4. lookup/attach for promptB = E2.ids + 9-token suffixB → picks E2 (longer
//      entry), shares its 6 full blocks (96 tokens); reuse logits equal a
//      from-zero forwardLogits bit-for-bit (max|Δ| = 0)
//   5. the parent E1 is still the first sufficient owner for its own 64-token
//      prefix: lookup/attach pick E1, reuse starts at 64
//   6. §3.9 unregister: removing E1 drops refs 2->1 on shared columns 0..3
//      (still pooled for E2, no column freed); removing E2 frees all 7 columns
//      through DeferredReleases (pending drained to 0), registry empty, lookup
//      misses
// All pool counts return to entries-only (7 referenced, free rest, pending 0)
// after each detach.

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(54)} ${detail}`)
  if (!ok) failed = true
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
  if (pageSize !== 16) throw new Error(`share-entry-test expects llama32 pageSize 16, got ${pageSize}`)
  const prefixIds = Array.from({ length: 4 * pageSize }, (_, i) => 2000 + ((i * 37 + 11) % 900))
  const suffixA = Array.from({ length: 2 * pageSize + 1 }, (_, i) => 4000 + ((i * 41 + 7) % 900))
  const suffixB = Array.from({ length: 9 }, (_, i) => 6000 + ((i * 53 + 3) % 900))
  const promptALen = prefixIds.length + suffixA.length
  console.log(`spec ${param} | pageSize ${pageSize} | prefix ${prefixIds.length}t/4pg | ` +
    `promptA ${promptALen}t | suffixB ${suffixB.length}t\n`)

  const res = await page.evaluate(
    (p, a, b) => window.__shareCheck(p, a, b), prefixIds, suffixA, suffixB,
  )

  check('E1 captured and attachable (4 blocks = 64 tokens)',
    res.attach1 && res.attach1.entryId === 'E1' && res.attach1.blocks === 4 &&
    res.attach1.tokens === 4 * pageSize &&
    res.poolAfterE1.counts.referenced === 4 &&
    res.poolAfterE1.counts.free === res.spec.poolPages - 4 &&
    res.poolAfterE1.pendingReleases === 0,
    `attach ${res.attach1 ? res.attach1.entryId : 'null'} blocks ${res.attach1?.blocks}, ` +
    `counts ${JSON.stringify(res.poolAfterE1.counts)}`)

  check('generate ran on the attached parent (4 tokens)',
    Array.isArray(res.genA) && res.genA.length === 4,
    `gen [${(res.genA || []).join(',')}]`)

  check('captureEntry while attached made a shared-prefix child (7 pages)',
    res.e2.sharedPrefix === true &&
    res.e2.columns.slice(0, 4).join(',') === res.e1.columns.join(',') &&
    res.e2.pages === 7 && Math.ceil(res.e2.tokens / pageSize) === 7 &&
    res.e2.tokens >= promptALen && res.e2.tokens < promptALen + pageSize,
    `e2 ${res.e2.tokens}t/${res.e2.pages}pg cols [${res.e2.columns.join(',')}], ` +
    `sharedPrefix ${res.e2.sharedPrefix}`)

  check('capture keeps refs, empties the sequence (same counts, mapped 0)',
    res.poolBeforeCapture2.mapped === 7 &&
    res.poolAfterCapture2.mapped === 0 && res.poolAfterCapture2.pendingReleases === 0 &&
    res.poolAfterCapture2.counts.referenced === 7 &&
    res.poolAfterCapture2.counts.free === res.spec.poolPages - 7,
    `before ${JSON.stringify(res.poolBeforeCapture2.counts)} mapped ${res.poolBeforeCapture2.mapped}; ` +
    `after ${JSON.stringify(res.poolAfterCapture2.counts)} mapped ${res.poolAfterCapture2.mapped}`)

  const refs = res.poolAfterE2.refs
  check('shared columns hold refs 2 (E1+E2), private refs 1, all pooled',
    refs.length === 7 && refs.slice(0, 4).every((r) => r === 2) &&
    refs.slice(4).every((r) => r === 1) && res.poolAfterE2.pooled.every((p) => p === true) &&
    res.poolAfterE2.counts.referenced === 7 &&
    res.poolAfterE2.counts.free === res.spec.poolPages - 7 &&
    res.poolAfterE2.pendingReleases === 0,
    `refs [${refs.join(',')}] pooled [${res.poolAfterE2.pooled.join(',')}] counts ${JSON.stringify(res.poolAfterE2.counts)}`)

  const rg = res.registryAfterE2 || []
  check('registry shows parent E1 (4pg/64t) and child E2 (7pg)',
    rg.find((r) => r.id === 'E1')?.pages === 4 && rg.find((r) => r.id === 'E1')?.tokens === 64 &&
    rg.find((r) => r.id === 'E2')?.pages === 7,
    rg.map((r) => `${r.id}:${r.pages}pg/${r.tokens}t`).join(' '))

  const blocksB = Math.floor(res.e2.tokens / pageSize)
  check('lookup for a longer prompt picks the child E2',
    res.lookB.entryId === 'E2' && res.lookB.blocks === blocksB &&
    res.lookB.tokens === blocksB * pageSize &&
    res.lookB.columns.join(',') === res.e2.columns.slice(0, blocksB).join(','),
    `entry ${res.lookB.entryId}, blocks ${res.lookB.blocks}, tokens ${res.lookB.tokens}, reason ${res.lookB.reason}`)

  check('attachResidentPrefix attaches the child\'s full blocks',
    res.attachB && res.attachB.entryId === 'E2' && res.attachB.blocks === blocksB &&
    res.attachB.tokens === blocksB * pageSize && res.attachB.matched === blocksB * pageSize,
    res.attachB ? `${res.attachB.entryId} blocks ${res.attachB.blocks} tokens ${res.attachB.tokens}` : 'null')

  check('reuse starts at the matched boundary',
    res.reusedStartPos === blocksB * pageSize,
    `startPos ${res.reusedStartPos} (expected ${blocksB * pageSize})`)

  check('pooled logits equal fresh from-zero prefill (max|Δ| = 0)',
    res.pooledVsFresh.n > 0 && res.pooledVsFresh.maxAbs === 0 && res.pooledVsFresh.diffs === 0,
    `max|Δ| ${res.pooledVsFresh.maxAbs.toExponential(2)} (${res.pooledVsFresh.diffs}/${res.pooledVsFresh.n} differ)`)

  check('detach returns the pool to entries-only state',
    res.poolAfterReuseDetach.counts.referenced === 7 &&
    res.poolAfterReuseDetach.counts.free === res.spec.poolPages - 7 &&
    res.poolAfterReuseDetach.pendingReleases === 0 &&
    res.poolAfterReuseDetach.mapped === 0,
    `counts ${JSON.stringify(res.poolAfterReuseDetach.counts)} pending ${res.poolAfterReuseDetach.pendingReleases}`)

  check('parent E1 still preferred for its own prefix (4 blocks / 64 tokens)',
    res.lookShort.entryId === 'E1' && res.lookShort.blocks === 4 &&
    res.lookShort.tokens === 4 * pageSize &&
    res.attachShort && res.attachShort.entryId === 'E1' && res.attachShort.blocks === 4 &&
    res.shortReusedStart === 4 * pageSize,
    `lookup ${res.lookShort.entryId} ${res.lookShort.blocks}b, attach ${res.attachShort?.entryId} ` +
    `${res.attachShort?.blocks}b, startPos ${res.shortReusedStart}`)

  check('pool end: entries-only (7 referenced, pending 0)',
    res.poolEnd.counts.referenced === 7 &&
    res.poolEnd.counts.free === res.spec.poolPages - 7 &&
    res.poolEnd.pendingReleases === 0 && res.poolEnd.mapped === 0,
    `counts ${JSON.stringify(res.poolEnd.counts)} pending ${res.poolEnd.pendingReleases}`)

  const u1 = res.unreg.afterE1
  check('unregister parent: shared refs 2→1 stay pooled, child keeps all 7 columns',
    u1.counts.referenced === 7 && u1.counts.free === res.spec.poolPages - 7 &&
    u1.pendingReleases === 0 &&
    u1.refs.length === 7 && u1.refs.every((r) => r === 1) &&
    u1.pooled.every((p) => p === true) &&
    u1.registry.length === 1 && u1.registry[0].id === 'E2' && u1.registry[0].pages === 7,
    `refs [${u1.refs.join(',')}] pooled [${u1.pooled.join(',')}] ` +
    `registry ${u1.registry.map((r) => `${r.id}:${r.pages}`).join(' ')}`)

  const u2 = res.unreg.afterE2
  check('unregister child: all 7 columns freed via DeferredReleases, registry empty',
    u2.counts.free === res.spec.poolPages && u2.counts.referenced === 0 &&
    u2.counts.cold === 0 && u2.pendingReleases === 0 &&
    u2.registry.length === 0 &&
    res.unreg.lookupEntryId === null && res.unreg.lookupBlocks === 0,
    `counts ${JSON.stringify(u2.counts)} pending ${u2.pendingReleases} ` +
    `registry ${u2.registry.length} lookup ${res.unreg.lookupEntryId}/${res.unreg.lookupBlocks} blocks`)

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: capture-while-attached produced a shared-prefix child entry; ` +
    'the child serves longer prompts bit-exactly, the parent still serves its own prefix, shared columns never ' +
    'double-free, and unregistering both entries returns every column to the pool.')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
