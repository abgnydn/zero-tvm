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

import { readFileSync } from 'node:fs'
import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'
// Default expectation is the fixed behaviour (bit-identical logits).
// Pass --expect-fail to assert the pre-fix behaviour (permutations must differ).
const EXPECT_FAIL = args.includes('--expect-fail')

// Five pages of prompt at pageSize 16, so a permutation has something to
// permute. Arbitrary ids in range for every spec's vocab.
const IDS = Array.from({ length: 88 }, (_, i) => 1000 + ((i * 37) % 900))

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(26)} ${detail}`)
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
  const maxPages = await page.evaluate(() => window.__maxPages())
  const nUsed = Math.ceil(IDS.length / 16)
  console.log(`spec ${param} | ${IDS.length} tokens = ${nUsed} pages of ${maxPages}\n`)

  // Permutations. Only the pages the prompt actually touches matter; the rest
  // stay put so the table remains a permutation of 0..maxPages-1.
  const ident = Array.from({ length: maxPages }, (_, i) => i)
  const perms = {
    'identity (control)': ident,
    'reverse used pages': ident.map((v, i) => (i < nUsed ? nUsed - 1 - i : v)),
    'rotate used by 1': ident.map((v, i) => (i < nUsed ? (i + 1) % nUsed : v)),
    'page 0 -> high page': (() => {
      const p = ident.slice()
      const hi = maxPages - 1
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

  console.log(`\n${EXPECT_FAIL
    ? 'asserted the pre-fix behaviour: readers honour the table, writers ignore it.'
    : 'asserted the writers HONOUR the page table: logits are bit-identical\n'
      + 'under every non-identity permutation (PAGING_PLAN §2.2).'}`)
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
