#!/usr/bin/env node
// CAPACITY-TEST — PAGING_PLAN §3.7: engine eviction under real capacity
// pressure (small-context llama32 spec).
//
//   node scripts/capacity-test.mjs [llama32]
//
// Drives window.__capacityCheck (model-smoke.html) with specWithCtx(llama32,
// 256) → poolPages 16 × pageSize 16, chunkedPrefill off, per-token path:
//   1. capture + register V (6 pages), M (4), F (6) — all 16 pool columns
//      referenced by registered entries, engine empty
//   2. prompt = M's 64 tokens + 33 new tokens = 97 tokens (7 pages); lookup /
//      attachResidentPrefix must serve M's 4 shared pages by reference (refs 2)
//   3. generatePipelined (17 tokens) must SECURE HEADROOM asynchronously:
//      prefill deficit = 7 − 4 = 3 columns; with no free/cold column the
//      registry evicts tail-first from the oldest equal-cost entry (V 2 pages →
//      floor 4, then F 1 page → 5), confirms GPU completion, and lets prefill
//      proceed; the last chained decode step opens logical page 7 at position
//      112 and evicts one more F page (5 → floor 4) through submitChained's
//      headroom check — the decode path exercises too
//   4. generated tokens must be bit-identical to a no-entry control engine
//   5. after generate: pool pendingReleases 0 (frees confirmed, not parked
//      until detach), 16 referenced / 0 free / 0 cold, 8 pages mapped;
//      registry V 4, M 4, F 4
//   6. detach frees only the 4 private columns → free 4, referenced 12,
//      pending 0, registry unchanged
//   7. blocking-path arm: a fresh engine with G (6 pages) runs forwardLogits
//      over a 12-page prompt; decodeToken's headroom evicts G 6 → 4 at the
//      page-11/12 crossings and its logits equal the no-entry control's
//      bit-for-bit (max|Δ| = 0)
// A build without §3.7 headroom throws "pool exhausted at logical page 4"
// here; the gate is the first run that exercises engine eviction on a GPU.

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(52)} ${detail}`)
  if (!ok) failed = true
}

const same = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => x === b[i])
const pagesOf = (reg, id) => reg?.find((r) => r.id === id)?.pages ?? -1
const tokensOf = (reg, id) => reg?.find((r) => r.id === id)?.tokens ?? -1

await startHarness()
try {
  const page = await newPage(`/model-smoke.html?model=${param}`)
  await page.waitForFunction(() => window.__phase === 'loaded' || window.__phase === 'error',
    { timeout: 8 * 60_000, polling: 1000 })
  if (await page.evaluate(() => window.__phase) === 'error') {
    throw new Error(await page.evaluate(() => window.__error))
  }
  const pageSize = await page.evaluate(() => window.__pageSize())
  if (pageSize !== 16) throw new Error(`capacity-test expects llama32 pageSize 16, got ${pageSize}`)
  const ctx = 256
  const poolPages = Math.ceil(ctx / pageSize) // 16
  const victimIds = Array.from({ length: 6 * pageSize }, (_, i) => 1000 + ((i * 37 + 11) % 900))
  const matchIds = Array.from({ length: 4 * pageSize }, (_, i) => 3000 + ((i * 41 + 7) % 900))
  const fillerIds = Array.from({ length: 6 * pageSize }, (_, i) => 5000 + ((i * 53 + 3) % 900))
  const suffix = Array.from({ length: 2 * pageSize + 1 }, (_, i) => 7000 + ((i * 29 + 5) % 900))
  const prompt = [...matchIds, ...suffix]
  const promptPages = Math.ceil(prompt.length / pageSize) // 7
  const maxTokens = 17 // last chained step lands at pos 112 → opens page 7 (decode headroom)
  const blockingVictimIds = Array.from({ length: 6 * pageSize }, (_, i) => 9000 + ((i * 31 + 17) % 900))
  const blockingPrompt = Array.from({ length: 12 * pageSize }, (_, i) => 11000 + ((i * 43 + 19) % 900))
  console.log(`spec ${param} | ctx ${ctx} → ${poolPages} pool pages × ${pageSize} | ` +
    `V 6pg, M 4pg, F 6pg | prompt ${prompt.length}t/${promptPages}pg, maxTokens ${maxTokens} | ` +
    `blocking arm G 6pg, forwardLogits ${blockingPrompt.length}t/12pg\n`)

  const res = await page.evaluate(
    (v, m, f, p, n, c, bv, bp) => window.__capacityCheck(v, m, f, p, n, {
      ctx: c, blockingVictimIds: bv, blockingPrompt: bp,
    }),
    victimIds, matchIds, fillerIds, prompt, maxTokens, ctx, blockingVictimIds, blockingPrompt,
  )

  check('small-pool spec (maxContext 256 → 16 pages)',
    res.spec.pageSize === pageSize && res.spec.poolPages === poolPages && res.spec.maxContext === ctx,
    `poolPages ${res.spec.poolPages}, maxContext ${res.spec.maxContext}`)

  check('three entries fill the pool (V6 M4 F6 = 16 referenced)',
    pagesOf(res.before.registry, 'V') === 6 && pagesOf(res.before.registry, 'M') === 4 &&
    pagesOf(res.before.registry, 'F') === 6 &&
    res.before.counts.free === 0 && res.before.counts.cold === 0 &&
    res.before.counts.referenced === poolPages &&
    res.before.pendingReleases === 0 && res.before.mapped === 0,
    `registry ${res.before.registry.map((r) => `${r.id}:${r.pages}`).join(' ')} | ` +
    `counts ${JSON.stringify(res.before.counts)} pending ${res.before.pendingReleases}`)

  const look = res.lookup
  check('lookup serves only M\'s 4 shared pages',
    look.entryId === 'M' && look.blocks === 4 && look.tokens === 4 * pageSize &&
    look.reason === 'unknown-block' && look.columns.length === 4,
    `entry ${look.entryId}, blocks ${look.blocks}, tokens ${look.tokens}, reason ${look.reason}`)

  const att = res.attached
  check('attachResidentPrefix attaches M by reference (refs 2, pooled)',
    !!att && att.entryId === 'M' && att.blocks === 4 && att.tokens === 4 * pageSize &&
    res.attachedView.mapped === 4 &&
    res.attachedView.sharedRefs.every((r) => r === 2) &&
    res.attachedView.sharedPooled.every((p) => p === true) &&
    res.attachedView.counts.free === 0 && res.attachedView.counts.referenced === poolPages,
    att ? `blocks ${att.blocks}, refs ${res.attachedView.sharedRefs.join(',')}, ` +
      `pooled ${res.attachedView.sharedPooled.join(',')}, counts ${JSON.stringify(res.attachedView.counts)}` : 'null')

  check('generate outpaced capacity — tokens equal no-entry control',
    res.gen.length === maxTokens && same(res.gen, res.control),
    `gen ${res.gen.length} tokens [${res.gen.slice(0, 4).join(',')}${res.gen.length > 4 ? ',…' : ''}] ` +
    `= control (${same(res.gen, res.control)})`)

  check('prefill + decode crossings evicted V 6→4 and F 6→4, M intact',
    pagesOf(res.afterGen.registry, 'V') === 4 && pagesOf(res.afterGen.registry, 'M') === 4 &&
    pagesOf(res.afterGen.registry, 'F') === 4 &&
    tokensOf(res.afterGen.registry, 'V') === 4 * pageSize &&
    tokensOf(res.afterGen.registry, 'M') === 4 * pageSize &&
    tokensOf(res.afterGen.registry, 'F') === 4 * pageSize,
    `registry ${res.afterGen.registry.map((r) => `${r.id}:${r.pages}pg/${r.tokens}t`).join(' ')}`)

  check('eviction frees were confirmed, not left pending',
    res.afterGen.pendingReleases === 0,
    `pendingReleases ${res.afterGen.pendingReleases}`)

  check('after generate: 16 referenced, 8 pages mapped (decode crossed a page)',
    res.afterGen.counts.free === 0 && res.afterGen.counts.cold === 0 &&
    res.afterGen.counts.referenced === poolPages && res.afterGen.mapped === promptPages + 1,
    `counts ${JSON.stringify(res.afterGen.counts)}, mapped ${res.afterGen.mapped}`)

  check('detach frees only the 4 private pages',
    res.afterDetach.counts.free === 4 && res.afterDetach.counts.cold === 0 &&
    res.afterDetach.counts.referenced === poolPages - 4 &&
    res.afterDetach.pendingReleases === 0 && res.afterDetach.mapped === 0,
    `counts ${JSON.stringify(res.afterDetach.counts)}, pending ${res.afterDetach.pendingReleases}, mapped ${res.afterDetach.mapped}`)

  check('registry unchanged by detach (V4 M4 F4)',
    pagesOf(res.afterDetach.registry, 'V') === 4 && pagesOf(res.afterDetach.registry, 'M') === 4 &&
    pagesOf(res.afterDetach.registry, 'F') === 4,
    res.afterDetach.registry.map((r) => `${r.id}:${r.pages}`).join(' '))

  const blk = res.blocking
  check('blocking forwardLogits arm: G 6→4, 12 pages mapped, pending 0',
    pagesOf(blk.before, 'G') === 6 && pagesOf(blk.after, 'G') === 4 &&
    tokensOf(blk.after, 'G') === 4 * pageSize &&
    blk.counts.free === 0 && blk.counts.cold === 0 && blk.counts.referenced === poolPages &&
    blk.mapped === 12 && blk.pendingReleases === 0,
    `G ${pagesOf(blk.before, 'G')}→${pagesOf(blk.after, 'G')}pg, counts ${JSON.stringify(blk.counts)}, ` +
    `mapped ${blk.mapped}, pending ${blk.pendingReleases}`)

  check('blocking forwardLogits logits equal no-entry control (max|Δ| = 0)',
    blk.maxAbs === 0 && blk.argArm === blk.argCtrl && Number.isFinite(blk.argArm),
    `max|Δ| ${blk.maxAbs.toExponential(2)}, argmax ${blk.argArm} vs ${blk.argCtrl}`)

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: eviction rescued a real allocation under capacity pressure; ` +
    'evicted columns were confirmed free before use, private pages detached, tokens matched the control.')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
