#!/usr/bin/env node
// PAGING-TEST — does the engine actually honour its KV page table?
//
//   node scripts/paging-test.mjs [qwen3mlx|llama32|qwen35] [--expect-fail]
//
// docs/PAGING_PLAN.md §0.4. The default assertion is BIT-IDENTICAL logits
// under every non-identity page-table permutation: the READERS (attention*)
// and the WRITERS (kv_append, qkv_fused*, qk_norm_rope_append,
// kv_quantize_int8) now both resolve page_table_values. `--expect-fail`
// restores the historical pre-fix expectation — permutations MUST change the
// logits — for checking old code or a deliberate regression.
//
// History: before Phase 2.2 the writers computed position / PAGE_SIZE and
// ignored the table, so a permuted table corrupted the cache. This script
// asserted that failure first (2026-08-10, recorded in PAGING_PLAN §0.4) and
// flips to bit-identity once the writers take the table. Written in this
// order on purpose: a test authored after the fix cannot tell "the kernels
// are right" from "the permutation never reached them".
//
// §3.3 additions (2026-12-23): the engine no longer fills the table with the
// identity at boot — logical pages are mapped from the resident pool as they
// are first touched. This script also runs:
//   - allocation order: ascending vs descending pool. The descending arm must
//     really have a DIFFERENT GPU table (read back and checked) and still
//     produce bit-identical logits and the same 8 greedy tokens; a 90-token
//     prompt + 8 generated tokens crosses into a new page during pipelined
//     decode.
//   - debugCompareReuse: the reused-tail pass vs a fresh full prefill must
//     agree at max|Δ| = 0, with the reuse actually taken (startPos > 0).

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'
// Default expectation is the fixed behaviour (bit-identical logits).
// Pass --expect-fail to assert the pre-fix behaviour (permutations must differ).
const EXPECT_FAIL = args.includes('--expect-fail')

// Pages of prompt: 88 tokens = 6 pages at pageSize 16. Arbitrary ids in range
// for every spec's vocab.
const IDS = Array.from({ length: 88 }, (_, i) => 1000 + ((i * 37) % 900))
// Allocation-order prompt: 90 tokens = 6 pages; 8 greedy tokens add decode
// positions 90..96, crossing into page 6 at position 96.
const ALLOC_IDS = Array.from({ length: 90 }, (_, i) => 1000 + ((i * 37) % 900))

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(34)} ${detail}`)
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
  const poolPages = await page.evaluate(() => window.__poolPages())
  const pageSize = await page.evaluate(() => window.__pageSize())
  const nUsed = Math.ceil(IDS.length / pageSize)
  console.log(`spec ${param} | ${IDS.length} tokens = ${nUsed} pages of ${poolPages} (pageSize ${pageSize})\n`)

  // Permutations. Only the pages the prompt actually touches matter; the rest
  // stay put so the table remains a permutation of 0..poolPages-1.
  const ident = Array.from({ length: poolPages }, (_, i) => i)
  const perms = {
    'identity (control)': ident,
    'reverse used pages': ident.map((v, i) => (i < nUsed ? nUsed - 1 - i : v)),
    'rotate used by 1': ident.map((v, i) => (i < nUsed ? (i + 1) % nUsed : v)),
    'page 0 -> high page': (() => {
      const p = ident.slice()
      const hi = poolPages - 1
      ;[p[0], p[hi]] = [p[hi], p[0]]
      return p
    })(),
  }

  // Variant sets can select DIFFERENT write kernels: on a qkNorm spec,
  // `fuseqk` routes decode through qk_norm_rope_append instead of
  // rope + kv_append; int8KV selects kv_quantize_int8 (words + scales, two
  // addressed arrays). On specs without qkNorm the fuseqk arm runs the same
  // path as scalar. Under the default expectation every mode must be
  // bit-identical under every permutation.
  const modes = [
    ['scalar', {}],
    ['shipped', { subgroups: true, matmul: 'tiled', splitK: 8 }],
    ['fuseqk', { fuseQkNorm: true }],
    ['int8KV', { int8KV: true, subgroups: true, matmul: 'tiled' }],
  ]

  for (const [modeName, v] of modes) {
    for (const [permName, perm] of Object.entries(perms)) {
      const { identity, permuted } = await page.evaluate(
        (ids, p, vv) => window.__pageTableCheck(ids, p, vv), IDS, perm, v)
      let maxAbs = 0
      let diffs = 0
      for (let i = 0; i < identity.length; i++) {
        const d = Math.abs(identity[i] - permuted[i])
        if (d !== 0) diffs++
        maxAbs = Math.max(maxAbs, d)
      }
      const isControl = permName.startsWith('identity')
      // Control must always be exactly 0 — same engine, same table, same
      // dispatches. If it is not, nothing else in this run means anything.
      const ok = isControl ? maxAbs === 0
        : EXPECT_FAIL ? maxAbs !== 0 : maxAbs === 0
      check(`${modeName} / ${permName}`, ok,
        `max|Δlogit| ${maxAbs.toExponential(2)}  (${diffs}/${identity.length} differ)`
        + (isControl ? '  <- must be 0' : EXPECT_FAIL ? '  <- must be nonzero' : '  <- must be 0'))
    }
  }

  // ── §3.3 allocation order ────────────────────────────────────────────────
  // The greedy sequence above stays inside pages 0..5 (allocation differences
  // would still be visible in the table, and the permutations already proved
  // table honouring). Here the reverse arm maps every logical page to the
  // HIGHEST free column, and the table is read back to prove the arm differs
  // before comparing outputs.
  const allocUsed = Math.ceil((ALLOC_IDS.length + 8) / pageSize)
  console.log(`\nallocation order: ${ALLOC_IDS.length} prompt + 8 generated tokens = ${allocUsed} pages of ${poolPages}\n`)
  for (const [modeName, v] of modes) {
    const { identity, reverse } = await page.evaluate(
      (ids, vv) => window.__pageAllocCheck(ids, vv), ALLOC_IDS, v)
    let maxAbs = 0
    let diffs = 0
    for (let i = 0; i < identity.logits.length; i++) {
      const d = Math.abs(identity.logits[i] - reverse.logits[i])
      if (d !== 0) diffs++
      maxAbs = Math.max(maxAbs, d)
    }
    const idTableOk = identity.table.slice(0, allocUsed).every((c, p) => c === p)
    const revTableOk = reverse.table.slice(0, allocUsed).every((c, p) => c === poolPages - 1 - p)
    const tableDiffers = identity.table.some((c, p) => c !== reverse.table[p])
    check(`${modeName} / ascending table`, idTableOk,
      `pages 0..${allocUsed - 1} -> columns 0..${allocUsed - 1}`)
    check(`${modeName} / descending table`, revTableOk,
      `pages 0..${allocUsed - 1} -> columns ${poolPages - 1}..${poolPages - allocUsed}`)
    check(`${modeName} / reverse differs`, tableDiffers,
      `page 0: ${identity.table[0]} vs ${reverse.table[0]}`)
    const tokensSame = identity.tokens.length > 0
      && identity.tokens.length === reverse.tokens.length
      && identity.tokens.every((t, i) => t === reverse.tokens[i])
    check(`${modeName} / reverse alloc tokens`, tokensSame,
      `${identity.tokens.length} generated tokens identical`
      + (tokensSame ? '' : ` — ${identity.tokens.join(',')} vs ${reverse.tokens.join(',')}`))
    check(`${modeName} / reverse alloc logits`, maxAbs === 0,
      `max|Δlogit| ${maxAbs.toExponential(2)}  (${diffs}/${identity.logits.length} differ)  <- must be 0`)
  }

  // ── §3.3 debugCompareReuse on the pool-allocated table ───────────────────
  const reuse = await page.evaluate((ids) => window.__reuseCheck(ids), IDS)
  check('reuse actually reused a prefix', reuse.startPos === IDS.length - 1,
    `startPos ${reuse.startPos} of ${reuse.promptLen}  <- must be promptLen - 1`)
  check('reuse max|Δ| = 0', reuse.maxAbsDiff === 0,
    `max|Δ| ${reuse.maxAbsDiff.toExponential(2)}  mean|Δ| ${reuse.meanAbsDiff.toExponential(2)}  <- must be 0`)

  console.log(`\n${EXPECT_FAIL
    ? 'asserted the pre-fix behaviour: readers honour the table, writers ignore it.'
    : 'asserted the writers HONOUR the page table, the allocator maps logical\n'
      + 'pages through pool columns (both orders), and reuse is bit-exact\n'
      + '(PAGING_PLAN §2.2 + §3.3).'}`)
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
