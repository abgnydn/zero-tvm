#!/usr/bin/env node
// CHAIN-PRESSURE-TEST — PAGING_PLAN §3.10: a shared-prefix child chain and
// whole-entry unregister under REAL capacity pressure (small-context llama32).
//
//   node scripts/chain-pressure-test.mjs [llama32]
//
// Drives window.__chainPressureCheck (model-smoke.html) with
// specWithCtx(llama32, 256) → poolPages 16 × pageSize 16, chunkedPrefill off:
//   1. E1 = capture(prefix 64t/4pg); attach E1, generate 4 tokens, capture
//      WHILE ATTACHED → child E2 sharing E1's 4 prefix columns + 3 private
//      suffix pages (7pg); X = 6pg filler entry → 13 referenced / 3 free
//   2. attach E2 to promptB (6 blocks / 96t): shared 0..3 refs 3 (E1,E2,seq),
//      private 4..5 refs 2 (E2,seq), tail 6 refs 1 (E2)
//   3. generatePipelined(65) opens pages 6..10: three pages come from free,
//      then page 9 evicts the child's sole private tail (E2 7→6 — the shared
//      prefix is never dropped) and page 10 evicts X's tail (X 6→5); tokens
//      equal a no-entry control and the shared/child-private page bytes are
//      unchanged
//   4. unregister E1 while attached (shared refs 3→2 stay pooled; lookup still
//      serves E2); detach then re-attach E2 while E1 is gone (11 referenced /
//      5 free before attach; attach shares 6 cols refs 2 pooled, mapped 6);
//      unregister E2 while attached (its 6 columns drop to refs 1 unpooled —
//      the attached sequence keeps them referenced; pending 0; registry X
//      only; lookup misses)
//   5. a continuation (reuseForwardLogits over promptB + genB + extra) replays
//      positions 96..189 (pages 6..11): five pages from free, page 11 under
//      pressure → X 5→4; logits equal a from-zero control bit-for-bit
//      (max|Δ| = 0)
//   6. detach frees only the sequence's columns (X 4 referenced, free 12,
//      pending 0); unregister X → all 16 free, pending 0, registry empty; a
//      fresh forwardLogits allocates from the full pool
//
// This closes the UNRUN item carried by §3.8/§3.9: shared-prefix chain
// eviction and whole-entry removal while other entries/sequences share
// columns, exercised on the GPU under real pool exhaustion.

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(56)} ${detail}`)
  if (!ok) failed = true
}

const same = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => x === b[i])
const pagesOf = (reg, id) => reg?.find((r) => r.id === id)?.pages ?? -1
const tokensOf = (reg, id) => reg?.find((r) => r.id === id)?.tokens ?? -1
const regText = (reg) => (reg || []).map((r) => `${r.id}:${r.pages}pg/${r.tokens}t`).join(' ') || '(empty)'

await startHarness()
try {
  const page = await newPage(`/model-smoke.html?model=${param}`)
  await page.waitForFunction(() => window.__phase === 'loaded' || window.__phase === 'error',
    { timeout: 8 * 60_000, polling: 1000 })
  if (await page.evaluate(() => window.__phase) === 'error') {
    throw new Error(await page.evaluate(() => window.__error))
  }
  const pageSize = await page.evaluate(() => window.__pageSize())
  if (pageSize !== 16) throw new Error(`chain-pressure-test expects llama32 pageSize 16, got ${pageSize}`)
  const ctx = 256
  const poolPages = Math.ceil(ctx / pageSize) // 16
  const prefixIds = Array.from({ length: 4 * pageSize }, (_, i) => 2000 + ((i * 37 + 11) % 900))
  const suffixA = Array.from({ length: 2 * pageSize + 1 }, (_, i) => 4000 + ((i * 41 + 7) % 900))
  const suffixB = Array.from({ length: 9 }, (_, i) => 6000 + ((i * 53 + 3) % 900))
  const fillerIds = Array.from({ length: 6 * pageSize }, (_, i) => 8000 + ((i * 43 + 17) % 900))
  const extraIds = Array.from({ length: pageSize }, (_, i) => 10000 + ((i * 47 + 5) % 900))
  const maxTokens = 65
  console.log(`spec ${param} | ctx ${ctx} → ${poolPages} pool pages × ${pageSize} | ` +
    `E1 ${prefixIds.length}t/4pg + E2 child 7pg + X ${fillerIds.length}t/6pg | ` +
    `generate ${maxTokens} tokens, continuation +${extraIds.length}t\n`)

  const res = await page.evaluate(
    (p, a, b, f, x, n) => window.__chainPressureCheck(p, a, b, f, x, { ctx: 256, maxTokens: n }),
    prefixIds, suffixA, suffixB, fillerIds, extraIds, maxTokens,
  )

  check('small-pool spec (maxContext 256 → 16 pages)',
    res.spec.pageSize === pageSize && res.spec.poolPages === poolPages && res.spec.maxContext === ctx,
    `poolPages ${res.spec.poolPages}, maxContext ${res.spec.maxContext}`)

  check('E1 captured + registered (4pg/64t), pool 4 referenced / 12 free',
    res.e1.tokens === 64 && res.e1.pages === 4 &&
    res.poolAfterE1.counts.referenced === 4 && res.poolAfterE1.counts.free === poolPages - 4 &&
    res.poolAfterE1.pendingReleases === 0 && res.poolAfterE1.mapped === 0,
    `E1 ${res.e1.pages}pg/${res.e1.tokens}t, counts ${JSON.stringify(res.poolAfterE1.counts)}`)

  check('E1 attaches for promptA and generates 4 tokens',
    res.attachA && res.attachA.entryId === 'E1' && res.attachA.blocks === 4 && res.genA.length === 4,
    `attach ${res.attachA ? `${res.attachA.entryId} ${res.attachA.blocks}b` : 'null'}, gen [${res.genA.join(',')}]`)

  check('E2 child shares E1 prefix (4 shared + 3 private), refs 2/1 pooled',
    res.e2.sharedPrefix === true && res.e2.pages === 7 &&
    res.e2.columns.slice(0, 4).join(',') === res.e1.columns.join(',') &&
    res.e2Refs.length === 7 && res.e2Refs.slice(0, 4).every((r) => r === 2) &&
    res.e2Refs.slice(4).every((r) => r === 1) && res.e2Pooled.every((p) => p === true) &&
    res.poolAfterE2.counts.referenced === 7 && res.poolAfterE2.counts.free === poolPages - 7 &&
    res.poolAfterE2.pendingReleases === 0,
    `E2 ${res.e2.pages}pg/${res.e2.tokens}t cols [${res.e2.columns.join(',')}], ` +
    `refs [${res.e2Refs.join(',')}] counts ${JSON.stringify(res.poolAfterE2.counts)}`)

  check('filler X fills the pool (6pg; 13 referenced / 3 free)',
    res.x.pages === 6 && res.x.tokens === 6 * pageSize &&
    res.poolAfterX.counts.referenced === 13 && res.poolAfterX.counts.free === 3 &&
    res.poolAfterX.pendingReleases === 0,
    `X ${res.x.pages}pg/${res.x.tokens}t, counts ${JSON.stringify(res.poolAfterX.counts)}`)

  const blocksB = Math.floor(res.e2.tokens / pageSize)
  check('lookup promptB picks child E2 (6 blocks / 96 tokens)',
    res.lookB.entryId === 'E2' && res.lookB.blocks === blocksB &&
    res.lookB.tokens === blocksB * pageSize && res.lookB.reason === 'prompt-exhausted' &&
    res.lookB.columns.join(',') === res.e2.columns.slice(0, blocksB).join(','),
    `entry ${res.lookB.entryId}, blocks ${res.lookB.blocks}, tokens ${res.lookB.tokens}, reason ${res.lookB.reason}`)

  check('attach E2 shares 4 prefix cols (refs 3) + 2 private (refs 2), tail refs 1',
    !!res.attachB && res.attachB.entryId === 'E2' && res.attachB.blocks === blocksB &&
    res.attachedView.pool.mapped === blocksB && res.attachedView.pool.pendingReleases === 0 &&
    res.attachedView.refs.length === 7 &&
    same(res.attachedView.refs, [3, 3, 3, 3, 2, 2, 1]) &&
    res.attachedView.pooled.every((p) => p === true) &&
    res.attachedView.pool.counts.referenced === 13 && res.attachedView.pool.counts.free === 3,
    `refs [${res.attachedView.refs.join(',')}] pooled [${res.attachedView.pooled.join(',')}] ` +
    `counts ${JSON.stringify(res.attachedView.pool.counts)}`)

  check('generate outpaced capacity — 65 tokens equal no-entry control',
    res.genB.length === maxTokens && same(res.genB, res.controlGen),
    `gen ${res.genB.length} tokens [${res.genB.slice(0, 4).join(',')}${res.genB.length > 4 ? ',…' : ''}] ` +
    `= control (${same(res.genB, res.controlGen)})`)

  check('eviction trimmed child private tail first (E2 7→6), then X (6→5)',
    pagesOf(res.afterGen.registry, 'E1') === 4 && tokensOf(res.afterGen.registry, 'E1') === 64 &&
    pagesOf(res.afterGen.registry, 'E2') === 6 && tokensOf(res.afterGen.registry, 'E2') === 6 * pageSize &&
    pagesOf(res.afterGen.registry, 'X') === 5 && tokensOf(res.afterGen.registry, 'X') === 5 * pageSize,
    `registry ${regText(res.afterGen.registry)}`)

  check('shared prefix never dropped: surviving E2 cols contiguous, refs 3/2 pooled',
    res.afterGen.lookE2.entryId === 'E2' && res.afterGen.lookE2.blocks === 6 &&
    res.afterGen.lookE2.columns.join(',') === res.e2.columns.slice(0, 6).join(',') &&
    res.afterGen.e2Refs.length === 6 && res.afterGen.e2Refs.slice(0, 4).every((r) => r === 3) &&
    res.afterGen.e2Refs.slice(4).every((r) => r === 2) && res.afterGen.e2Pooled.every((p) => p === true) &&
    res.afterGen.lookX.entryId === 'X' && res.afterGen.lookX.blocks === 5 &&
    res.afterGen.lookX.columns.join(',') === res.x.columns.slice(0, 5).join(','),
    `E2 cols [${res.afterGen.lookE2.columns.join(',')}] refs [${res.afterGen.e2Refs.join(',')}], ` +
    `X cols [${res.afterGen.lookX.columns.join(',')}]`)

  const promptBLen = res.e2.tokens + suffixB.length
  const lastGenPos = promptBLen + maxTokens - 2
  const expectedMappedGen = Math.floor(lastGenPos / pageSize) + 1
  check('after generate: 11 pages mapped, 16 referenced / 0 free / 0 pending',
    res.afterGen.pool.mapped === expectedMappedGen &&
    res.afterGen.pool.counts.referenced === poolPages && res.afterGen.pool.counts.free === 0 &&
    res.afterGen.pool.counts.cold === 0 && res.afterGen.pool.pendingReleases === 0,
    `mapped ${res.afterGen.pool.mapped} (expected ${expectedMappedGen}), ` +
    `counts ${JSON.stringify(res.afterGen.pool.counts)}, pending ${res.afterGen.pool.pendingReleases}`)

  check('shared + child-private page bytes unchanged by eviction',
    res.afterGen.sharedBytesDiff === 0 && res.afterGen.childPrivBytesDiff === 0,
    `shared diff ${res.afterGen.sharedBytesDiff}B, child-private diff ${res.afterGen.childPrivBytesDiff}B`)

  check('unregister E1 while attached: shared refs 3→2 stay pooled, counts unchanged',
    res.unregE1.pool.counts.referenced === poolPages && res.unregE1.pool.counts.free === 0 &&
    res.unregE1.pool.pendingReleases === 0 &&
    res.unregE1.refs.length === 6 && res.unregE1.refs.every((r) => r === 2) &&
    res.unregE1.pooled.every((p) => p === true) &&
    pagesOf(res.unregE1.registry, 'E1') === -1 &&
    pagesOf(res.unregE1.registry, 'E2') === 6 && pagesOf(res.unregE1.registry, 'X') === 5,
    `refs [${res.unregE1.refs.join(',')}] pooled [${res.unregE1.pooled.join(',')}] ` +
    `registry ${regText(res.unregE1.registry)}`)

  check('lookup still serves E2 after E1 is gone',
    res.unregE1.look.entryId === 'E2' && res.unregE1.look.blocks === 6 &&
    res.unregE1.look.tokens === 6 * pageSize,
    `lookup ${res.unregE1.look.entryId} ${res.unregE1.look.blocks}b/${res.unregE1.look.tokens}t`)

  const det = res.reattach.afterParentUnregDetach
  check('detach after parent unregister leaves E2+X (11 referenced / 5 free)',
    det.counts.referenced === 11 && det.counts.free === 5 && det.counts.cold === 0 &&
    det.pendingReleases === 0 && det.mapped === 0,
    `counts ${JSON.stringify(det.counts)}, pending ${det.pendingReleases}, mapped ${det.mapped}`)

  const re = res.reattach
  check('re-attach E2 after parent unregister: 6 blocks, refs 2 pooled, mapped 6',
    !!re.attach && re.attach.entryId === 'E2' && re.attach.blocks === blocksB &&
    re.attach.tokens === blocksB * pageSize &&
    re.pool.mapped === blocksB && re.pool.pendingReleases === 0 &&
    re.refs.length === 6 && re.refs.every((r) => r === 2) &&
    re.pooled.every((p) => p === true) &&
    re.pool.counts.referenced === 11 && re.pool.counts.free === 5,
    re.attach ? `${re.attach.entryId} ${re.attach.blocks}b/${re.attach.tokens}t, ` +
      `refs [${re.refs.join(',')}] counts ${JSON.stringify(re.pool.counts)}` : 'null')

  check('unregister E2 while attached: refs 1 unpooled, still referenced, pending 0',
    res.unregE2.pool.counts.referenced === 11 && res.unregE2.pool.counts.free === 5 &&
    res.unregE2.pool.pendingReleases === 0 &&
    res.unregE2.refs.length === 6 && res.unregE2.refs.every((r) => r === 1) &&
    res.unregE2.pooled.every((p) => p === false) &&
    res.unregE2.registry.length === 1 && res.unregE2.registry[0].id === 'X' &&
    pagesOf(res.unregE2.registry, 'X') === 5 &&
    res.unregE2.look.entryId === null && res.unregE2.look.blocks === 0,
    `refs [${res.unregE2.refs.join(',')}] pooled [${res.unregE2.pooled.join(',')}] ` +
    `counts ${JSON.stringify(res.unregE2.pool.counts)} ` +
    `registry ${regText(res.unregE2.registry)} lookup ${res.unregE2.look.entryId}/${res.unregE2.look.blocks}`)

  const expectedStart = blocksB * pageSize
  check('continuation crosses page 11 under pressure (X 5→4), logits equal control',
    res.cont.startPos === expectedStart &&
    res.cont.maxAbs === 0 && res.cont.diffs === 0 && res.cont.nLogits > 0 &&
    pagesOf(res.cont.registry, 'X') === 4 && tokensOf(res.cont.registry, 'X') === 4 * pageSize &&
    res.cont.lookX.entryId === 'X' && res.cont.lookX.blocks === 4 &&
    res.cont.lookX.columns.join(',') === res.x.columns.slice(0, 4).join(','),
    `startPos ${res.cont.startPos} (expected ${expectedStart}), max|Δ| ${res.cont.maxAbs.toExponential(2)} ` +
    `(${res.cont.diffs}/${res.cont.nLogits} differ), registry ${regText(res.cont.registry)}`)

  const expectedMappedCont = Math.ceil((promptBLen + maxTokens + extraIds.length) / pageSize)
  check('after continuation: 12 pages mapped, 16 referenced / 0 free / 0 pending',
    res.cont.pool.mapped === expectedMappedCont &&
    res.cont.pool.counts.referenced === poolPages && res.cont.pool.counts.free === 0 &&
    res.cont.pool.counts.cold === 0 && res.cont.pool.pendingReleases === 0 &&
    res.cont.sharedBytesDiff === 0 && res.cont.childPrivBytesDiff === 0,
    `mapped ${res.cont.pool.mapped} (expected ${expectedMappedCont}), ` +
    `counts ${JSON.stringify(res.cont.pool.counts)}, shared diff ${res.cont.sharedBytesDiff}B, ` +
    `child-private diff ${res.cont.childPrivBytesDiff}B`)

  check('detach frees only the sequence columns: X 4 referenced / 12 free / pending 0',
    res.afterDetach.pool.counts.referenced === 4 &&
    res.afterDetach.pool.counts.free === poolPages - 4 &&
    res.afterDetach.pool.counts.cold === 0 && res.afterDetach.pool.pendingReleases === 0 &&
    res.afterDetach.pool.mapped === 0 &&
    res.afterDetach.registry.length === 1 && res.afterDetach.registry[0].id === 'X' &&
    res.afterDetach.registry[0].pages === 4 &&
    res.afterDetach.look.entryId === null && res.afterDetach.look.blocks === 0,
    `counts ${JSON.stringify(res.afterDetach.pool.counts)}, pending ${res.afterDetach.pool.pendingReleases}, ` +
    `registry ${regText(res.afterDetach.registry)}`)

  check('unregister X: all 16 columns free, pending 0, registry empty',
    res.unregX.pool.counts.free === poolPages && res.unregX.pool.counts.referenced === 0 &&
    res.unregX.pool.counts.cold === 0 && res.unregX.pool.pendingReleases === 0 &&
    res.unregX.registry.length === 0 &&
    res.unregX.look.entryId === null && res.unregX.look.blocks === 0,
    `counts ${JSON.stringify(res.unregX.pool.counts)}, pending ${res.unregX.pool.pendingReleases}, ` +
    `registry ${res.unregX.registry.length}`)

  const freshPages = Math.ceil((prefixIds.length + extraIds.length) / pageSize)
  check('fresh forwardLogits allocates from the full pool; detach returns all 16 free',
    res.fresh.nLogits > 0 && res.fresh.pool.mapped === freshPages &&
    res.fresh.pool.counts.referenced === freshPages &&
    res.fresh.pool.counts.free === poolPages - freshPages &&
    res.fresh.pool.pendingReleases === 0 &&
    res.fresh.pool.pooledMapped.length === freshPages &&
    res.fresh.pool.pooledMapped.every((p) => p === false) &&
    res.fresh.poolDetached.counts.free === poolPages &&
    res.fresh.poolDetached.counts.referenced === 0 &&
    res.fresh.poolDetached.mapped === 0,
    `fresh mapped ${res.fresh.pool.mapped}/${freshPages} counts ${JSON.stringify(res.fresh.pool.counts)} ` +
    `pooled ${res.fresh.pool.pooledMapped.join(',')}; detached ${JSON.stringify(res.fresh.poolDetached.counts)}`)

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: shared-prefix chain eviction under capacity pressure trims only ` +
    'private tails, unregister leaves an attached sequence valid and bit-exact, and every column returns to the pool.')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
