#!/usr/bin/env node
// ATTACH-TEST — PAGING_PLAN §3.4: resident attach + tail-page copy-on-write.
//
//   node scripts/attach-test.mjs [llama32] [--descending]
//
// Drives window.__attachCheck (model-smoke.html) on a fresh engine per mode
// (f16 KV, int8 KV; default ascending pool, --descending for the reverse
// allocation order). The protocol per mode:
//
//   1. forwardLogits(entryIds) prefills an entry of non-page-aligned length
//      (3 full pages + a 5-token tail at pageSize 16); captureEntry() freezes
//      it as a resident entry and empties the engine.
//   2. Two different continuations each: attachEntry → full pages shared by
//      reference (refs 2, pooled), the partial tail copied on write into a
//      fresh private column (entry tail column untouched, refs 1), GPU page
//      table reflects the attached mapping; reuseForwardLogits must start at
//      the entry boundary and its logits must equal a from-zero forwardLogits
//      of the same prompt bit-for-bit (max|Δ| = 0); then detach() must return
//      shared pages to the entry and free the private pages.
//   3. A divergent prompt rewinding BELOW the attached boundary must throw
//      (never overwrite shared slots), and misuse (double attach, capture
//      while attached) must refuse; entry bytes must be unchanged.
//   4. A 23-token continuation (≥ CHUNK_MIN) drives generatePipelined through
//      the chunked-prefill path from the mid-page boundary; its tokens must
//      equal the from-zero control and getLastPrefill().reused must be the
//      entry length.
//
// The entry tail bytes are read back from the GPU before and after each arm:
// a missing COW overwrites them (and the column/ref assertions go red too).

import { startHarness, stopHarness, newPage } from '../tests/e2e/harness.ts'

const args = process.argv.slice(2)
const param = args.find((a) => !a.startsWith('--')) ?? 'llama32'
const ORDER = args.includes('--descending') ? 'descending' : 'ascending'

const mkIds = (len, a, b) => Array.from({ length: len }, (_, i) => 1000 + ((i * a + b) % 900))

let failed = false
const check = (name, ok, detail) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(48)} ${detail}`)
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
  const tailSlots = Math.max(1, Math.floor(pageSize / 3))
  const L = 3 * pageSize + tailSlots
  const armLen = pageSize - tailSlots + 1 // crosses into page `pages` exactly
  const entryIds = mkIds(L, 37, 0)
  const armA = mkIds(armLen, 53, 11)
  const armB = mkIds(armLen, 71, 307)
  const chunkCont = mkIds(pageSize + 7, 41, 88)
  const pages = Math.ceil(L / pageSize)
  const full = Math.floor(L / pageSize)
  console.log(`spec ${param} | pageSize ${pageSize} poolPages ${await page.evaluate(() => window.__poolPages())} | ` +
    `entry ${L} tokens = ${full} full + ${tailSlots} tail slots (${pages} pages); arms ${armLen} tokens; chunk ${chunkCont.length} tokens\n`)

  const modes = [
    ['f16', { int8KV: false }],
    ['int8KV', { int8KV: true }],
  ]
  for (const [modeName, m] of modes) {
    const res = await page.evaluate(
      (ids, arms, opts) => window.__attachCheck(ids, arms, opts),
      entryIds, [armA, armB],
      { int8KV: m.int8KV, order: ORDER, chunkCont, chunkGen: 4 },
    )
    const ent = res.entry
    const cap = res.spec.poolPages
    const tag = `${modeName}${ORDER === 'descending' ? '/desc' : ''}`

    check(`${tag} / entry shape`,
      ent.tokens === L && ent.pages === pages && ent.full === full && ent.hasTail === true && ent.columns.length === pages,
      `${ent.tokens} tokens -> ${ent.columns.length} cols [${ent.columns.join(',')}]`)
    check(`${tag} / entry columns distinct`,
      new Set(ent.columns).size === pages, `${pages} distinct columns`)
    check(`${tag} / prefill mapping`,
      res.afterPrefill.mapped.length === pages && res.afterPrefill.mapped.every((x, p) => x.page === p && x.column === ent.columns[p]),
      `mapped [${res.afterPrefill.mapped.map((x) => x.column).join(',')}]`)

    const capOk = res.captured.mapped.length === 0 &&
      res.captured.counts.referenced === pages &&
      res.captured.counts.free === cap - pages &&
      res.captured.pendingReleases === 0 &&
      ent.columns.every((c) => res.captured.refs[c] === 1 && res.captured.pooled[c] === true && res.captured.state[c] === 'referenced')
    check(`${tag} / capture pools every page`, capOk,
      `referenced ${res.captured.counts.referenced}/${pages}, free ${res.captured.counts.free}, refs 1 pooled true`)

    res.arms.forEach((arm, i) => {
      const at = `${tag} / arm ${i === 0 ? 'A' : 'B'}`
      const a = arm.attached
      const mapped = a.mapped
      const tailCol = ent.tailColumn
      const fullShareOk = mapped.length === pages &&
        Array.from({ length: full }, (_, p) => p).every((p) =>
          mapped[p].column === ent.columns[p] && a.refs[mapped[p].column] === 2 &&
          a.pooled[mapped[p].column] === true && a.state[mapped[p].column] === 'referenced')
      check(`${at} / full pages shared by ref`, fullShareOk,
        `pages 0..${full - 1} -> entry cols [${mapped.slice(0, full).map((x) => x.column).join(',')}] refs 2`)
      const privTail = mapped[full]?.column
      const tailOk = mapped.length === pages && privTail !== undefined && privTail !== tailCol &&
        a.refs[privTail] === 1 && a.pooled[privTail] === false &&
        a.refs[tailCol] === 1 && a.pooled[tailCol] === true &&
        a.counts.referenced === pages + 1 && a.counts.free === cap - pages - 1
      check(`${at} / private COW tail`, tailOk,
        `entry tail col ${tailCol} (refs ${a.refs[tailCol]}, pooled ${a.pooled[tailCol]}) vs ` +
        `mapped tail col ${privTail} (refs ${privTail !== undefined ? a.refs[privTail] : '-'}, pooled ${privTail !== undefined ? a.pooled[privTail] : '-'})`)
      check(`${at} / GPU table reflects attach`,
        arm.tableAttached.length === pages && arm.tableAttached.every((c, p) => c === mapped[p].column),
        `table [${arm.tableAttached.join(',')}]`)
      check(`${at} / reuse starts at entry boundary`, arm.startPos === L,
        `startPos ${arm.startPos} of ${arm.promptLen} (entry ${L})`)

      const rl = arm.reusedLogits
      const fl = arm.freshLogits
      let maxAbs = 0
      let diffs = 0
      for (let k = 0; k < rl.length; k++) {
        const d = Math.abs(rl[k] - fl[k])
        if (d !== 0) diffs++
        if (d > maxAbs) maxAbs = d
      }
      check(`${at} / reused logits === fresh`,
        rl.length === fl.length && rl.length > 0 && maxAbs === 0,
        `max|dlogit| ${maxAbs.toExponential(2)} (${diffs}/${rl.length} differ)`)

      check(`${at} / entry bytes untouched (COW)`,
        arm.tailBytesChanged === 0 && arm.tailScaleBytesChanged === 0 && arm.full0BytesChanged === 0,
        `tail dbytes ${arm.tailBytesChanged}, scales d ${arm.tailScaleBytesChanged}, full0 d ${arm.full0BytesChanged}`)

      const mar = arm.mappedAfterReuse
      const grew = Math.ceil((L + (i === 0 ? armA.length : armB.length)) / pageSize)
      const extOk = mar.mapped.length === grew && mar.mapped[full].column === privTail &&
        Array.from({ length: full }, (_, p) => p).every((p) =>
          mar.mapped[p].column === ent.columns[p] && mar.refs[ent.columns[p]] === 2 && mar.pooled[ent.columns[p]])
      check(`${at} / extension maps only private pages`, extOk,
        `mapped ${mar.mapped.length} pages (expected ${grew}), shared prefix refs 2`)

      const d = arm.detached
      const detOk = d.mapped.length === 0 && d.pendingReleases === 0 &&
        d.counts.referenced === pages && d.counts.free === cap - pages &&
        ent.columns.every((c) => d.refs[c] === 1 && d.pooled[c] === true && d.state[c] === 'referenced')
      check(`${at} / detach releases private pages`, detOk,
        `mapped 0; entry refs 1; referenced ${d.counts.referenced}, free ${d.counts.free}, pending ${d.pendingReleases}`)

      const c2 = arm.clean
      check(`${at} / clean after fresh control`,
        c2.mapped.length === 0 && c2.counts.referenced === pages && c2.pendingReleases === 0,
        `referenced ${c2.counts.referenced}, pending ${c2.pendingReleases}`)
    })

    const g = res.guard
    check(`${tag} / divergent rewind refused`,
      g.threw === true && /attached|shared|detach/i.test(g.message),
      g.threw ? g.message.slice(0, 100) : 'did not throw')
    check(`${tag} / guard wrote no bytes`, g.tailBytesChanged === 0, `tail dbytes ${g.tailBytesChanged}`)
    check(`${tag} / double attach refused`, /already attached/.test(g.doubleAttach), g.doubleAttach.slice(0, 90))
    check(`${tag} / capture while attached refused`, /attached|detach/i.test(g.captureAttached), g.captureAttached.slice(0, 90))
    check(`${tag} / divergent chunked rewind refused`,
      g.chunkThrew === true && /chunk prefill|shared|detach/i.test(g.chunkMessage),
      g.chunkThrew ? g.chunkMessage.slice(0, 100) : 'did not throw')
    check(`${tag} / chunk guard wrote no bytes`, g.chunkFullLastBytesChanged === 0,
      `last full-page dbytes ${g.chunkFullLastBytesChanged}`)

    const ch = res.chunk
    check(`${tag} / chunk arm reused prefix`,
      !!ch && ch.reused === L && ch.attachedTokens.length === 4,
      ch ? `reused ${ch.reused}, generated [${ch.attachedTokens.join(',')}], chunks ${ch.chunks}` : 'missing')
    check(`${tag} / chunked attach tokens === fresh`,
      !!ch && ch.chunks >= 1 && ch.attachedTokens.length === ch.freshTokens.length &&
      ch.attachedTokens.every((t, k) => t === ch.freshTokens[k]),
      ch ? `chunks ${ch.chunks}, [${ch.attachedTokens.join(',')}] vs [${ch.freshTokens.join(',')}]` : 'missing')
  }

  const gpuErrs = await page.evaluate(() => window.__gpuErrs())
  check('GPU errors', gpuErrs === 0, `${gpuErrs} uncaptured`)

  console.log(`\n${failed ? 'FAILED' : 'PASSED'}: attach shares full pages by reference, COWs only the partial tail page, ` +
    `reuse starts at the entry boundary with bit-identical logits, rewinds below the boundary refuse, and chunked ` +
    `prefill from the mid-page boundary matches a from-zero control (PAGING_PLAN §3.4).`)
} finally {
  await stopHarness()
}
process.exit(failed ? 1 : 0)
