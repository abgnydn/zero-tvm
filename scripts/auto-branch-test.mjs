#!/usr/bin/env node
// AUTO-BRANCH-TEST — PAGING_PLAN §3.11: automatic branch retention and
// resident switching in generatePipelined (small-context llama32).
//
//   node scripts/auto-branch-test.mjs [llama32]
//
// Drives window.__autoBranchCheck (model-smoke.html) with
// specWithCtx(llama32, 1024) → poolPages 64 × pageSize 16, in four arms:
// per-token prefill, chunked prefill on (asserts chunks > 0 so it cannot
// silently degrade), int8 KV (allocKVPagesInt8 + variants.int8KV) on
// per-token prefill, and int8 KV + chunked prefill together:
//   1. A = P(64t) + suffixA(36t) = 100t, generate 4 → absorbed 103t/7pg, no
//      auto entry (nothing to retain or attach yet)
//   2. B = P + suffixB diverges at 64 → auto-branch captures A as auto:1 and
//      attaches 4 blocks/64t; tokens equal a fresh control; A cols shared
//      refs 2, private 1; 10 referenced / 54 free
//   3. A2 = A's 103 ids + 9t = 112t → captures B as auto:2 (child sharing A's
//      4 prefix cols), attaches auto:1 6 blocks/96t; tokens equal control;
//      refs [3,3,3,3,2,2,1]; 12 referenced / 52 free; mapped 8
//   4. C, D, E branches at 64 capture auto:3/4/5 and attach auto:1 4 blocks;
//      at auto:5 the 4-entry cap evicts LRU auto:2 (B); its columns leave the
//      registry and are either free or reused privately by the next sequence
//      (pending 0); tokens equal controls
//   5. detach() → empty engine; A2 attaches auto:3 6 blocks/96t with no
//      capture (better-resident-prefix)
//   6. escape: C now diverges at 64 below the 96t attached floor with the
//      current state equal to auto:3's ids → no capture, detach + attach
//      auto:4 6 blocks/96t (escape-attached-floor); tokens equal control;
//      registry unchanged at 4 entries
//   7. prune: external unregister of auto:5 (D), then an extension G (no
//      branch, tokens = control), then divergent F captures G as auto:6; with
//      the pruned cap the registry is [auto:1, auto:3, auto:4, auto:6] (no
//      extra live eviction, tokens = control)

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(64)} ${detail}`)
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
const unionSize = (...lists) => new Set(lists.flat(Infinity)).size
const snapCounts = (p) => JSON.stringify(p.counts)

const checkArm = (res, tag, requireChunks) => {
  const name = (s) => `${tag}: ${s}`
  check(name('small-pool spec (maxContext 1024 → 64 pages)'),
    res.spec.pageSize === 16 && res.spec.poolPages === 64 && res.spec.maxContext === 1024,
    `poolPages ${res.spec.poolPages}, maxContext ${res.spec.maxContext}`)

  check(name('A: first branch has no auto-branch; tokens equal control'),
    same(res.genA, res.ctrlA) && res.genA.length === 4 &&
    res.afterA.prefill.reused === 0 && res.afterA.prefill.autoBranch === null &&
    res.afterA.registry === null &&
    res.afterA.pool.mapped.length === 7 &&
    res.afterA.pool.counts.referenced === 7 && res.afterA.pool.counts.free === 57 &&
    res.afterA.pool.pending === 0 &&
    (!requireChunks || res.afterA.prefill.chunks > 0),
    `gen [${res.genA.join(',')}] = ctrl (${same(res.genA, res.ctrlA)}), reused ${res.afterA.prefill.reused}, ` +
    `chunks ${res.afterA.prefill.chunks}, registry ${res.afterA.registry === null ? 'null' : rowText(res.afterA.registry)}, ` +
    `counts ${snapCounts(res.afterA.pool)}`)

  const aCols = rowOf(res.afterB.registry, 'auto:1')?.columns || []
  const afterB = res.afterB
  const bSharedRefs = aCols.slice(0, 4).map((c) => afterB.pool.refs[c])
  const bPrivRefs = aCols.slice(4).map((c) => afterB.pool.refs[c])
  const mappedB = afterB.pool.mapped
  check(name('B: retains A (auto:1), attaches 4 blocks/64t; tokens = control'),
    same(res.genB, res.ctrlB) && res.genB.length === 4 &&
    afterB.prefill.reused === 64 && afterB.prefill.lcp === 64 &&
    afterB.prefill.absorbed === 103 &&
    objSame(afterB.prefill.autoBranch, { reason: 'retain-discarded', captured: 'auto:1', attached: 'auto:1' }) &&
    afterB.registry?.length === 1 &&
    rowOf(afterB.registry, 'auto:1')?.pages === 7 && rowOf(afterB.registry, 'auto:1')?.tokens === 103,
    `tokens ${same(res.genB, res.ctrlB)}, reused ${afterB.prefill.reused}, lcp ${afterB.prefill.lcp}/${afterB.prefill.absorbed}, ` +
    `auto ${JSON.stringify(afterB.prefill.autoBranch)}, registry ${rowText(afterB.registry)}`)

  check(name('B: shared refs 2 pooled, private 1; 10 referenced / 54 free / 7 mapped'),
    same(bSharedRefs, [2, 2, 2, 2]) && bPrivRefs.every((r) => r === 1) &&
    aCols.slice(0, 4).every((c) => afterB.pool.pooled[c] === true) &&
    afterB.pool.counts.referenced === 10 && afterB.pool.counts.free === 54 &&
    afterB.pool.counts.cold === 0 && afterB.pool.pending === 0 &&
    mappedB.length === 7 &&
    same(mappedB.slice(0, 4).map((m) => m.column), aCols.slice(0, 4)) &&
    mappedB.slice(4).every((m) => !aCols.includes(m.column)),
    `refs [${bSharedRefs.join(',')}|${bPrivRefs.join(',')}] counts ${snapCounts(afterB.pool)}, ` +
    `mapped ${mappedB.map((m) => m.column).join(',')}`)

  const afterA2 = res.afterA2
  const a2Cols = rowOf(afterA2.registry, 'auto:1')?.columns || []
  const bEntryCols = rowOf(afterA2.registry, 'auto:2')?.columns || []
  const a2Refs = a2Cols.slice(0, 6).map((c) => afterA2.pool.refs[c])
  const bPrivCols = bEntryCols.filter((c) => !a2Cols.includes(c))
  check(name('A2: captures B (auto:2), attaches auto:1 6 blocks/96t; tokens = control'),
    same(res.genA2, res.ctrlA2) && res.genA2.length === 4 &&
    afterA2.prefill.reused === 96 && afterA2.prefill.lcp === 64 &&
    afterA2.prefill.absorbed === 103 &&
    objSame(afterA2.prefill.autoBranch, { reason: 'retain-discarded', captured: 'auto:2', attached: 'auto:1' }) &&
    afterA2.registry?.length === 2 &&
    rowOf(afterA2.registry, 'auto:1')?.pages === 7 && rowOf(afterA2.registry, 'auto:1')?.tokens === 103 &&
    rowOf(afterA2.registry, 'auto:2')?.pages === 7 && rowOf(afterA2.registry, 'auto:2')?.tokens === 103,
    `tokens ${same(res.genA2, res.ctrlA2)}, reused ${afterA2.prefill.reused}, ` +
    `auto ${JSON.stringify(afterA2.prefill.autoBranch)}, registry ${rowText(afterA2.registry)}`)

  check(name('A2: child shares 4 cols, 3 private; refs [3,3,3,3,2,2,1]; 12 referenced / 8 mapped'),
    same(bEntryCols.slice(0, 4), a2Cols.slice(0, 4)) &&
    bPrivCols.length === 3 && bPrivCols.every((c) => !a2Cols.includes(c)) &&
    a2Cols.length === 7 && same(a2Refs, [3, 3, 3, 3, 2, 2]) &&
    afterA2.pool.refs[a2Cols[6]] === 1 &&
    bPrivCols.every((c) => afterA2.pool.refs[c] === 1) &&
    afterA2.pool.counts.referenced === 12 && afterA2.pool.counts.free === 52 &&
    afterA2.pool.pending === 0 && afterA2.pool.mapped.length === 8 &&
    same(afterA2.pool.mapped.slice(0, 6).map((m) => m.column), a2Cols.slice(0, 6)) &&
    afterA2.pool.mapped.slice(6).every((m) => !afterA2.registry.flatMap((r) => r.columns).includes(m.column)),
    `refs [${a2Refs.join(',')}] B priv [${bPrivCols.join(',')}] counts ${snapCounts(afterA2.pool)}, ` +
    `mapped ${afterA2.pool.mapped.length}`)

  const afterE = res.afterE
  const idsAfterE = (afterE.registry || []).map((r) => r.id)
  const bColsAll = rowOf(afterA2.registry, 'auto:2')?.columns || []
  const freedB = bColsAll.filter((c) => !a2Cols.includes(c))
  const unionE = unionSize((afterE.registry || []).map((r) => r.columns), afterE.pool.mapped.map((m) => m.column))
  check(name('C, D, E: retain auto:3/4/5 and attach 64t; tokens equal controls'),
    same(res.genC, res.ctrlC) && res.genC.length === 4 &&
    same(res.genD, res.ctrlD) && res.genD.length === 4 &&
    same(res.genE, res.ctrlE) && res.genE.length === 4 &&
    res.prefillC.reused === 64 &&
    objSame(res.prefillC.autoBranch, { reason: 'retain-discarded', captured: 'auto:3', attached: 'auto:1' }) &&
    res.prefillD.reused === 64 &&
    objSame(res.prefillD.autoBranch, { reason: 'retain-discarded', captured: 'auto:4', attached: 'auto:1' }) &&
    res.prefillE.reused === 64 &&
    objSame(res.prefillE.autoBranch, { reason: 'retain-discarded', captured: 'auto:5', attached: 'auto:1' }),
    `tokens ${same(res.genC, res.ctrlC)}/${same(res.genD, res.ctrlD)}/${same(res.genE, res.ctrlE)} ` +
    `reused ${res.prefillC.reused}/${res.prefillD.reused}/${res.prefillE.reused} ` +
    `auto ${JSON.stringify(res.prefillC.autoBranch)} ${JSON.stringify(res.prefillD.autoBranch)} ${JSON.stringify(res.prefillE.autoBranch)}`)

  const remainingCols = (afterE.registry || []).flatMap((r) => r.columns)
  const mappedColsE = afterE.pool.mapped.map((m) => m.column)
  check(name('E: cap evicted LRU auto:2 (B); B cols released; registry A/A2/C/D'),
    same(idsAfterE, ['auto:1', 'auto:3', 'auto:4', 'auto:5']) &&
    rowOf(afterE.registry, 'auto:1')?.pages === 7 && rowOf(afterE.registry, 'auto:3')?.pages === 8 &&
    rowOf(afterE.registry, 'auto:4')?.pages === 7 && rowOf(afterE.registry, 'auto:5')?.pages === 7 &&
    rowOf(afterE.registry, 'auto:2') === null &&
    freedB.length === 3 &&
    freedB.every((c) => !remainingCols.includes(c) &&
      (afterE.pool.state[c] === 'free' ||
        (mappedColsE.includes(c) && afterE.pool.refs[c] === 1 && afterE.pool.pooled[c] === false))) &&
    afterE.pool.pending === 0 &&
    afterE.pool.counts.referenced === unionE &&
    afterE.pool.counts.free === 64 - unionE &&
    afterE.pool.counts.cold === 0 &&
    afterE.pool.mapped.length === 7 &&
    (afterE.registry || []).every((r) => same(r.columns.slice(0, 4), a2Cols.slice(0, 4))),
    `ids [${idsAfterE.join(',')}] freedB [${freedB.map((c) => `${c}:${afterE.pool.state[c]}/${afterE.pool.refs[c]}`).join(',')}] ` +
    `counts ${snapCounts(afterE.pool)} union ${unionE} pending ${afterE.pool.pending}`)

  const det = res.afterEmptyDetach
  const unionDet = unionSize((det.registry || []).map((r) => r.columns))
  check(name('detach leaves engine empty; entries keep 15 columns referenced'),
    det.pool.mapped.length === 0 && det.pool.pending === 0 &&
    det.pool.counts.referenced === unionDet && det.pool.counts.free === 64 - unionDet &&
    det.registry?.length === 4,
    `counts ${snapCounts(det.pool)}, union ${unionDet}, pending ${det.pool.pending}`)

  const ea = res.afterEmptyAttach
  const unionEA = unionSize((ea.registry || []).map((r) => r.columns), ea.pool.mapped.map((m) => m.column))
  check(name('empty engine attaches auto:3 6 blocks/96t (better-resident-prefix)'),
    same(res.genA2b, res.ctrlA2) && res.genA2b.length === 4 &&
    ea.prefill.reused === 96 && ea.prefill.lcp === 0 && ea.prefill.absorbed === 0 &&
    objSame(ea.prefill.autoBranch, { reason: 'better-resident-prefix', captured: null, attached: 'auto:3' }) &&
    ea.pool.mapped.length === 8 && ea.pool.pending === 0 &&
    same((ea.registry || []).map((r) => r.id), idsAfterE) &&
    ea.pool.counts.referenced === unionEA && ea.pool.counts.free === 64 - unionEA,
    `tokens ${same(res.genA2b, res.ctrlA2)}, reused ${ea.prefill.reused}, ` +
    `auto ${JSON.stringify(ea.prefill.autoBranch)}, mapped ${ea.pool.mapped.length}, ` +
    `counts ${snapCounts(ea.pool)} union ${unionEA}`)

  const esc = res.afterEscape
  const unionEsc = unionSize((esc.registry || []).map((r) => r.columns), esc.pool.mapped.map((m) => m.column))
  check(name('C escapes 96t attached floor: no capture, detach + attach auto:4 6 blocks/96t'),
    same(res.genCb, res.ctrlC) && res.genCb.length === 4 &&
    esc.prefill.reused === 96 && esc.prefill.lcp === 64 && esc.prefill.absorbed === 115 &&
    objSame(esc.prefill.autoBranch, { reason: 'escape-attached-floor', captured: null, attached: 'auto:4' }) &&
    same((esc.registry || []).map((r) => r.id), idsAfterE) &&
    esc.pool.mapped.length === 7 && esc.pool.pending === 0 &&
    esc.pool.counts.referenced === unionEsc && esc.pool.counts.free === 64 - unionEsc,
    `tokens ${same(res.genCb, res.ctrlC)}, reused ${esc.prefill.reused}, ` +
    `auto ${JSON.stringify(esc.prefill.autoBranch)}, ` +
    `registry [${(esc.registry || []).map((r) => r.id).join(',')}], counts ${snapCounts(esc.pool)} union ${unionEsc}`)

  const ud = res.afterUnregD
  const udIds = (ud.registry || []).map((r) => r.id)
  const unionUd = unionSize((ud.registry || []).map((r) => r.columns), ud.pool.mapped.map((m) => m.column))
  check(name('external unregister auto:5 (D) prunes its auto id (registry 3, pending 0)'),
    same(udIds, ['auto:1', 'auto:3', 'auto:4']) &&
    ud.pool.pending === 0 && ud.pool.mapped.length === 7 &&
    ud.pool.counts.referenced === unionUd && ud.pool.counts.free === 64 - unionUd,
    `ids [${udIds.join(',')}] counts ${snapCounts(ud.pool)} union ${unionUd}`)

  const g = res.afterG
  const gIds = (g.registry || []).map((r) => r.id)
  check(name('G extends attached C by 16t with no auto-branch; tokens = control'),
    same(res.genG, res.ctrlG) && res.genG.length === 4 && res.prefillG.reused === 103 &&
    res.prefillG.lcp === 103 && res.prefillG.absorbed === 103 &&
    res.prefillG.autoBranch === null &&
    same(gIds, ['auto:1', 'auto:3', 'auto:4']) &&
    g.pool.mapped.length === 8 && g.pool.pending === 0,
    `tokens ${same(res.genG, res.ctrlG)}, reused ${res.prefillG.reused}, ` +
    `auto ${JSON.stringify(res.prefillG.autoBranch)}, ids [${gIds.join(',')}], mapped ${g.pool.mapped.length}`)

  const f = res.afterF
  const fIds = (f.registry || []).map((r) => r.id)
  const unionF = unionSize((f.registry || []).map((r) => r.columns), f.pool.mapped.map((m) => m.column))
  check(name('F captures G as auto:6; pruned cap keeps A/A2/C/G4 (no extra eviction)'),
    same(res.genF, res.ctrlF) && res.genF.length === 4 &&
    res.prefillF.reused === 64 && res.prefillF.lcp === 64 && res.prefillF.absorbed === 122 &&
    objSame(res.prefillF.autoBranch, { reason: 'retain-discarded', captured: 'auto:6', attached: 'auto:1' }) &&
    same(fIds, ['auto:1', 'auto:3', 'auto:4', 'auto:6']) &&
    f.pool.mapped.length === 7 && f.pool.pending === 0 &&
    f.pool.counts.referenced === unionF && f.pool.counts.free === 64 - unionF,
    `tokens ${same(res.genF, res.ctrlF)}, reused ${res.prefillF.reused}, ` +
    `auto ${JSON.stringify(res.prefillF.autoBranch)}, ids [${fIds.join(',')}], ` +
    `counts ${snapCounts(f.pool)} union ${unionF}`)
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
  if (pageSize !== 16) throw new Error(`auto-branch-test expects llama32 pageSize 16, got ${pageSize}`)
  const ctx = 1024
  const poolPages = Math.ceil(ctx / pageSize) // 64
  const mk = (base, len) => Array.from({ length: len }, (_, i) => base + ((i * 41 + 7) % 900))
  const prefixIds = Array.from({ length: 4 * pageSize }, (_, i) => 2000 + ((i * 37 + 11) % 900))
  const suffixA = mk(4000, 2 * pageSize + 4)
  const suffixB = mk(5000, 2 * pageSize + 4)
  const suffixA2 = mk(9000, 9)
  const suffixC = mk(6000, 2 * pageSize + 4)
  const suffixD = mk(7000, 2 * pageSize + 4)
  const suffixE = mk(8000, 2 * pageSize + 4)
  const suffixF = mk(11000, 2 * pageSize + 4)
  const suffixG = mk(12000, pageSize)
  const maxTokens = 4
  console.log(`spec ${param} | ctx ${ctx} → ${poolPages} pool pages × ${pageSize} | ` +
    `P 64t + suffix 36t; A2 extends A by 9t; G extends C by 16t; generate ${maxTokens} tokens | arms: per-token, chunked, int8KV, int8KV+chunked\n`)

  const arms = [
    { tag: 'per-token', chunked: false, int8KV: false },
    { tag: 'chunked', chunked: true, int8KV: false },
    { tag: 'int8KV', chunked: false, int8KV: true },
    { tag: 'int8KV+chunked', chunked: true, int8KV: true },
  ]
  for (const arm of arms) {
    const res = await page.evaluate(
      (p, a, b, a2, c, d, e, f, g, n, ch, i8) =>
        window.__autoBranchCheck(p, a, b, a2, c, d, e, f, g, { ctx: 1024, maxTokens: n, chunked: ch, int8KV: i8 }),
      prefixIds, suffixA, suffixB, suffixA2, suffixC, suffixD, suffixE, suffixF, suffixG, maxTokens, arm.chunked, arm.int8KV,
    )
    checkArm(res, arm.tag, arm.chunked)
  }

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: generatePipelined retained every discarded branch, revisited ` +
    'earlier branches by page-column reference with bit-identical tokens, bounded auto entries by evicting the LRU one, ' +
    'and escaped an attached floor without rewriting shared pages (per-token, chunked, int8KV, int8KV+chunked arms).')
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
