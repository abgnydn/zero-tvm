#!/usr/bin/env node
// AUTO-BRANCH-STRESS-TEST — PAGING_PLAN §3.12: autoBranch under real pool
// pressure and across exportKV/importKV (poolSave/poolTryRestore shape).
//
//   node scripts/auto-branch-stress-test.mjs [llama32]
//
// Part 1 — capacity pressure (window.__autoBranchPressureCheck, ctx 256 →
// 16 pages × 16 tokens, chunkedPrefill off):
//   A (7pg) → B captures auto:1, attaches 4 blocks (10 referenced / 6 free)
//   → A2 captures auto:2, attaches 6 blocks, maps 8 (12 referenced / 4 free)
//   → C captures auto:3 (8pg/115t), attaches 4 blocks (15 referenced / 1 free)
//   → D captures auto:4, attaches 4 blocks; prefill needs 3 pages with 1 free
//   so ensurePoolHeadroom reclaim(2) trims the currently attached auto:1's
//   private tail (7→6pg/96t) then auto:3's (8→7pg/112t); D maps 7, tokens =
//   control; pool full (16 referenced / 0 free / 0 pending)
//   → E captures D as auto:5 (5 > cap 4) → evicts LRU auto:2 (B), freeing
//   its 3 private columns; prefill reuses them after attaching auto:1 4
//   blocks; tokens = control; registry [auto:1,auto:3,auto:4,auto:5]
//   (6,7,7,7 pages / 96,112,103,103 tokens); 16 referenced / 0 free.
//
// Part 2 — export/import (window.__autoBranchPoolCheck, ctx 1024 → 64 pages):
//   arm A → B attaches auto:1 (attachedFloor 64); exportKV() WHILE ATTACHED
//   returns tokens 103 = promptB + genB[0..2]; fresh autoBranch imp engine
//   importKV(snap) = true, 7 mapped / 7 referenced / 57 free; continuation
//   snap.ids + extra (112t) reuses 103, tokens = control, mapped 8; divergent
//   C (100t) on the imported engine captures the continuation as auto:1 and
//   attaches 4 blocks/64t, tokens = control, registry auto:1 8pg/115t,
//   11 referenced / 53 free / mapped 7. Part 2 runs twice: arm with ascending
//   columns and arm with descending columns (permuted page table for the
//   exportKV columnOf gather), import always into an ascending engine.

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(62)} ${detail}`)
  if (!ok) failed = true
}

const same = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => x === b[i])
const objSame = (a, b) => {
  if (!a || !b) return a === b
  const ka = Object.keys(a).sort()
  const kb = Object.keys(b).sort()
  return same(ka, kb) && ka.every((k) => a[k] === b[k])
}
const rowOf = (reg, id) => reg?.find((r) => r.id === id) ?? null
const rowText = (reg) => (reg || []).map((r) => `${r.id}:${r.pages}pg/${r.tokens}t`).join(' ') || '(null)'
const ids = (reg) => (reg || []).map((r) => r.id)
const pagesOf = (reg) => (reg || []).map((r) => r.pages)
const tokensOf = (reg) => (reg || []).map((r) => r.tokens)
const unionSize = (...lists) => new Set(lists.flat(Infinity)).size
const countsText = (p) => JSON.stringify(p.counts)

await startHarness()
try {
  const page = await newPage(`/model-smoke.html?model=${param}`)
  await page.waitForFunction(() => window.__phase === 'loaded' || window.__phase === 'error',
    { timeout: 8 * 60_000, polling: 1000 })
  if (await page.evaluate(() => window.__phase) === 'error') {
    throw new Error(await page.evaluate(() => window.__error))
  }
  const pageSize = await page.evaluate(() => window.__pageSize())
  if (pageSize !== 16) throw new Error(`auto-branch-stress-test expects llama32 pageSize 16, got ${pageSize}`)
  const mk = (base, len) => Array.from({ length: len }, (_, i) => base + ((i * 41 + 7) % 900))
  const prefixIds = Array.from({ length: 4 * pageSize }, (_, i) => 2000 + ((i * 37 + 11) % 900))
  const suffixA = mk(4000, 2 * pageSize + 4)
  const suffixB = mk(5000, 2 * pageSize + 4)
  const suffixA2 = mk(9000, 9)
  const suffixC = mk(6000, 2 * pageSize + 4)
  const suffixD = mk(7000, 2 * pageSize + 4)
  const suffixE = mk(8000, 2 * pageSize + 4)

  // ---------- Part 1: capacity pressure ----------
  console.log(`Part 1 — capacity pressure: ctx 256 → 16 pages × ${pageSize}, A..E prompts 100t, T=4\n`)
  const p = await page.evaluate(
    (pre, a, b, a2, c, d, e) => window.__autoBranchPressureCheck(pre, a, b, a2, c, d, e, { ctx: 256, maxTokens: 4 }),
    prefixIds, suffixA, suffixB, suffixA2, suffixC, suffixD, suffixE,
  )
  check('pressure: spec 16 pages × 16 tokens',
    p.spec.pageSize === 16 && p.spec.poolPages === 16 && p.spec.maxContext === 256,
    `poolPages ${p.spec.poolPages}, maxContext ${p.spec.maxContext}`)

  check('pressure A: 7 mapped / 7 referenced / 9 free; tokens = control',
    same(p.genA, p.ctrlA) && p.genA.length === 4 && p.afterA.registry === null &&
    p.afterA.pool.mapped.length === 7 && p.afterA.pool.counts.referenced === 7 &&
    p.afterA.pool.counts.free === 9 && p.afterA.pool.pending === 0,
    `counts ${countsText(p.afterA.pool)} mapped ${p.afterA.pool.mapped.length}`)

  check('pressure B: retains auto:1, attaches 64t, tokens = control; 10 referenced / 6 free',
    same(p.genB, p.ctrlB) && p.genB.length === 4 && p.afterB.prefill.reused === 64 &&
    objSame(p.afterB.prefill.autoBranch, { reason: 'retain-discarded', captured: 'auto:1', attached: 'auto:1' }) &&
    same(ids(p.afterB.registry), ['auto:1']) && pagesOf(p.afterB.registry)[0] === 7 &&
    p.afterB.pool.counts.referenced === 10 && p.afterB.pool.counts.free === 6 &&
    p.afterB.pool.pending === 0,
    `auto ${JSON.stringify(p.afterB.prefill.autoBranch)}, counts ${countsText(p.afterB.pool)}`)

  check('pressure A2: captures auto:2, attaches 96t, tokens = control; 12 referenced / 4 free',
    same(p.genA2, p.ctrlA2) && p.genA2.length === 4 && p.afterA2.prefill.reused === 96 &&
    objSame(p.afterA2.prefill.autoBranch, { reason: 'retain-discarded', captured: 'auto:2', attached: 'auto:1' }) &&
    same(ids(p.afterA2.registry), ['auto:1', 'auto:2']) &&
    p.afterA2.pool.mapped.length === 8 &&
    p.afterA2.pool.counts.referenced === 12 && p.afterA2.pool.counts.free === 4,
    `auto ${JSON.stringify(p.afterA2.prefill.autoBranch)}, counts ${countsText(p.afterA2.pool)}`)

  check('pressure C: captures auto:3 (8pg/115t), attaches 64t; 15 referenced / 1 free',
    same(p.genC, p.ctrlC) && p.genC.length === 4 && p.prefillC.reused === 64 &&
    objSame(p.prefillC.autoBranch, { reason: 'retain-discarded', captured: 'auto:3', attached: 'auto:1' }) &&
    same(pagesOf(p.afterC.registry), [7, 7, 8]) && same(tokensOf(p.afterC.registry), [103, 103, 115]) &&
    p.afterC.pool.mapped.length === 7 &&
    p.afterC.pool.counts.referenced === 15 && p.afterC.pool.counts.free === 1 &&
    p.afterC.pool.pending === 0,
    `registry ${rowText(p.afterC.registry)}, counts ${countsText(p.afterC.pool)}`)

  check('pressure D: headroom trims currently attached auto:1 7→6pg/96t and auto:3 8→7pg/112t; tokens = control',
    same(p.genD, p.ctrlD) && p.genD.length === 4 && p.prefillD.reused === 64 && p.prefillD.lcp === 64 && p.prefillD.absorbed === 103 &&
    objSame(p.prefillD.autoBranch, { reason: 'retain-discarded', captured: 'auto:4', attached: 'auto:1' }) &&
    same(ids(p.afterD.registry), ['auto:1', 'auto:2', 'auto:3', 'auto:4']) &&
    same(pagesOf(p.afterD.registry), [6, 7, 7, 7]) &&
    same(tokensOf(p.afterD.registry), [96, 103, 112, 103]) &&
    p.afterD.pool.mapped.length === 7 &&
    p.afterD.pool.counts.referenced === 16 && p.afterD.pool.counts.free === 0 &&
    p.afterD.pool.counts.cold === 0 && p.afterD.pool.pending === 0,
    `registry ${rowText(p.afterD.registry)}, counts ${countsText(p.afterD.pool)} pending ${p.afterD.pool.pending}`)

  const unionE = unionSize((p.afterE.registry || []).map((r) => r.columns), p.afterE.pool.mapped.map((m) => m.column))
  check('pressure E: cap evicts LRU auto:2 (B), frees columns, reuses for prefill; tokens = control',
    same(p.genE, p.ctrlE) && p.genE.length === 4 && p.prefillE.reused === 64 &&
    objSame(p.prefillE.autoBranch, { reason: 'retain-discarded', captured: 'auto:5', attached: 'auto:1' }) &&
    same(ids(p.afterE.registry), ['auto:1', 'auto:3', 'auto:4', 'auto:5']) &&
    same(pagesOf(p.afterE.registry), [6, 7, 7, 7]) &&
    same(tokensOf(p.afterE.registry), [96, 112, 103, 103]) &&
    p.afterE.pool.mapped.length === 7 &&
    p.afterE.pool.counts.referenced === unionE && unionE === 16 &&
    p.afterE.pool.counts.free === 0 && p.afterE.pool.pending === 0,
    `registry ${rowText(p.afterE.registry)}, counts ${countsText(p.afterE.pool)} union ${unionE}`)

  // ---------- Part 2: export/import on auto-branched attached state ----------
  const extraIds = mk(13000, 9)
  for (const order of ['ascending', 'descending']) {
    const tag = order === 'ascending' ? 'pool' : 'pool-desc'
    console.log(`\nPart 2 — exportKV/importKV (${order} arm columns): ctx 1024 → 64 pages × ${pageSize}, T=4\n`)
    const pool = await page.evaluate(
      (pre, a, b, ex, c, ord) => window.__autoBranchPoolCheck(pre, a, b, ex, c, { ctx: 1024, maxTokens: 4, order: ord }),
      prefixIds, suffixA, suffixB, extraIds, suffixC, order,
    )
    check(`${tag}: spec 64 pages; A/B tokens = control; B attached auto:1 7pg/103t`,
      pool.spec.poolPages === 64 && pool.spec.maxContext === 1024 &&
      same(pool.genA, pool.ctrlA) && pool.genA.length === 4 &&
      same(pool.genB, pool.ctrlB) && pool.genB.length === 4 &&
      pool.afterB.prefill.reused === 64 &&
      objSame(pool.afterB.prefill.autoBranch, { reason: 'retain-discarded', captured: 'auto:1', attached: 'auto:1' }) &&
      rowOf(pool.afterB.registry, 'auto:1')?.pages === 7 &&
      rowOf(pool.afterB.registry, 'auto:1')?.tokens === 103,
      `auto ${JSON.stringify(pool.afterB.prefill.autoBranch)}, registry ${rowText(pool.afterB.registry)}`)

    check(`${tag}: exportKV while attached returns tokens 103 = promptB + genB[0..2]`,
      pool.snapOk === true && pool.snapTokens === 103 && pool.snapIdsLen === 103 && pool.snapLayers > 0,
      `snapOk ${pool.snapOk}, tokens ${pool.snapTokens}, ids ${pool.snapIdsLen}, layers ${pool.snapLayers}`)

    check(`${tag}: importKV accepted; 7 mapped / 7 referenced / 57 free / pending 0`,
      pool.imported === true && pool.afterImport?.pool.mapped.length === 7 &&
      pool.afterImport?.pool.counts.referenced === 7 && pool.afterImport?.pool.counts.free === 57 &&
      pool.afterImport?.pool.pending === 0,
      `imported ${pool.imported}, counts ${pool.afterImport ? countsText(pool.afterImport.pool) : 'null'}`)

    const cont = pool.cont
    check(`${tag}: continuation reuses 103, tokens = control, mapped 8 / 8 referenced`,
      !!cont && same(cont.genCont, cont.ctrlCont) && cont.genCont.length === 4 &&
      cont.prefillCont.reused === 103 && cont.prefillCont.lcp === 103 && cont.prefillCont.absorbed === 103 &&
      cont.prefillCont.autoBranch === null &&
      cont.afterCont.pool.mapped.length === 8 &&
      cont.afterCont.pool.counts.referenced === 8 && cont.afterCont.pool.counts.free === 56 &&
      cont.afterCont.pool.pending === 0,
      cont ? `reused ${cont.prefillCont.reused}, tokens ${same(cont.genCont, cont.ctrlCont)}, ` +
        `counts ${countsText(cont.afterCont.pool)}` : 'missing')

    const div = pool.div
    check(`${tag}: divergent C captures continuation as auto:1, attaches 64t, tokens = control`,
      !!div && same(div.genC, div.ctrlC) && div.genC.length === 4 &&
      div.prefillPC.reused === 64 && div.prefillPC.lcp === 64 && div.prefillPC.absorbed === 115 &&
      objSame(div.prefillPC.autoBranch, { reason: 'retain-discarded', captured: 'auto:1', attached: 'auto:1' }) &&
      same(ids(div.afterPC.registry), ['auto:1']) &&
      rowOf(div.afterPC.registry, 'auto:1')?.pages === 8 &&
      rowOf(div.afterPC.registry, 'auto:1')?.tokens === 115 &&
      div.afterPC.pool.mapped.length === 7 &&
      div.afterPC.pool.counts.referenced === 11 && div.afterPC.pool.counts.free === 53 &&
      div.afterPC.pool.pending === 0,
      div ? `reused ${div.prefillPC.reused}, auto ${JSON.stringify(div.prefillPC.autoBranch)}, ` +
        `registry ${rowText(div.afterPC.registry)}, counts ${countsText(div.afterPC.pool)}` : 'missing')
  }

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: autoBranch survives a full small pool — ` +
    'headroom trims auto entries\' private tails (including the currently attached entry) and cap eviction frees ' +
    'the LRU branch, all tokens bit-identical to controls — and exportKV/importKV round-trips an attached ' +
    'auto-branched state (ascending and descending arm columns) with a continuation and a later divergent capture.')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
