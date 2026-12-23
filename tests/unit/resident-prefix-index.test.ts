/**
 * UNIT TESTS — resident prefix index + §3.6 decoy/overlap contracts
 * (docs/PAGING_PLAN.md §3.6, layering prefix-pool.ts §1.2 over
 * resident-entry-pool.ts §3.5 and sequence-page-table.ts §3.4).
 *
 * The decoy is tested headlessly here for STRUCTURE (which blocks a lookup may
 * serve, exact-id proof, truncation awareness, physical aliasing); the GPU
 * gate scripts/decoy-test.mjs carries the logits half under shipped variants.
 *
 * Mutation teeth: ignoring the walk/entry columns and serving the entry's full
 * column list past a divergence fails the token-900 test; sharing the partial
 * tail instead of keeping it private fails the overlap test.
 */

import { describe, expect, it } from 'vitest'
import { PageColumnPool } from '../../src/zero-tvm/page-column-pool.js'
import { SequencePageTable } from '../../src/zero-tvm/sequence-page-table.js'
import { ResidentEntryPool } from '../../src/zero-tvm/resident-entry-pool.js'
import { lookupResidentPrefix, matchToEntry } from '../../src/zero-tvm/resident-prefix-index.js'

const PAGE = 16
const ROOT = '00000000000000000000000000000000'
const FLOOR = 4
const changedAt = 900 // the plan's decoy index (token 900 of 1000)

/** Mirror DecodeEngine.captureEntry: allocate pages, hand the entry one
 *  pooled live reference per column, drop the sequence's mapping. */
const makeEntry = (pool: PageColumnPool, tokens: number, base = 1000) => {
  const seq = new SequencePageTable(pool, PAGE)
  const pages = Math.ceil(tokens / PAGE)
  seq.ensurePages(pages)
  const columns = seq.columnsSnapshot()
  for (const c of columns) {
    pool.markPooled(c)
    pool.retain(c)
  }
  for (const c of seq.dropMappings()) pool.release(c)
  return { ids: Array.from({ length: tokens }, (_, i) => base + i), columns }
}

describe('lookupResidentPrefix — chain-hash match over resident entries (§3.6)', () => {
  it('refuses to serve past token 900 of 1000 (the decoy)', () => {
    const pool = new PageColumnPool(80)
    const entry = makeEntry(pool, 1000) // 62 full pages + a partial tail = 63 pages
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: FLOOR })
    reg.register('D', entry)

    // B matches D except one token deep in the prefix (900), plus a 4-token suffix.
    const bPrefix = entry.ids.slice()
    bPrefix[changedAt] = entry.ids[changedAt] + 5000
    const prompt = [...bPrefix, 9001, 9002, 9003, 9004]

    const m = lookupResidentPrefix(reg, ROOT, prompt)
    const blocksBefore = Math.floor(changedAt / PAGE) // 56 blocks = 896 tokens
    expect(m.entryId).toBe('D')
    expect(m.blocks).toBe(blocksBefore)
    expect(m.tokens).toBe(blocksBefore * PAGE)
    expect(m.tokens).toBeLessThan(changedAt) // stopped BEFORE the changed token
    expect(m.reason).toBe('unknown-block')
    expect(m.hashes).toHaveLength(blocksBefore)
    expect(m.columns).toEqual(entry.columns.slice(0, blocksBefore))
    expect(m.ids).toEqual(prompt.slice(0, blocksBefore * PAGE))

    // The matched prefix is page-aligned and attachable: blocks columns, no tail.
    const aligned = matchToEntry(m)
    expect(aligned.ids.length).toBe(blocksBefore * PAGE)
    expect(aligned.columns).toEqual(entry.columns.slice(0, blocksBefore))
    expect(Math.ceil(aligned.ids.length / PAGE)).toBe(aligned.columns.length)

    // A prompt that really extends D matches every FULL block (62) — never the
    // partial tail page; the walk stops on prompt exhaustion.
    const good = [...entry.ids, 9001, 9002, 9003, 9004]
    const g = lookupResidentPrefix(reg, ROOT, good)
    expect(g.entryId).toBe('D')
    expect(g.blocks).toBe(62)
    expect(g.tokens).toBe(62 * PAGE)
    expect(g.reason).toBe('prompt-exhausted')
    expect(g.columns).toEqual(entry.columns.slice(0, 62))
  })

  it('returns no entry for empty prompts/registries and when block 0 itself differs', () => {
    const pool = new PageColumnPool(20)
    const entry = makeEntry(pool, 48)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: FLOOR })
    expect(lookupResidentPrefix(reg, ROOT, entry.ids).entryId).toBeNull()
    reg.register('D', entry)
    expect(lookupResidentPrefix(reg, ROOT, []).entryId).toBeNull()
    const mismatch0 = entry.ids.slice()
    mismatch0[0] = 424242
    const m = lookupResidentPrefix(reg, ROOT, mismatch0)
    expect(m.entryId).toBeNull()
    expect(m.blocks).toBe(0)
    expect(m.tokens).toBe(0)
  })

  it('reflects registry truncation immediately (no stale cached block)', () => {
    const pool = new PageColumnPool(80)
    const entry = makeEntry(pool, 1000)
    const originalCols = entry.columns.slice()
    const originalIds = entry.ids.slice()
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: FLOOR })
    reg.register('D', entry)

    // Before truncation the same prompt matches 62 full blocks.
    const prompt = [...originalIds, 77, 78]
    expect(lookupResidentPrefix(reg, ROOT, prompt).blocks).toBe(62)

    // Truncate to 50 pages: the walk may now serve at most 50 blocks (800 tokens).
    expect(reg.truncate('D', 50)).toBeGreaterThan(0)
    const m = lookupResidentPrefix(reg, ROOT, prompt)
    expect(m.entryId).toBe('D')
    expect(m.blocks).toBe(50)
    expect(m.tokens).toBe(50 * PAGE)
    expect(m.reason).toBe('unknown-block')
    expect(m.columns).toEqual(originalCols.slice(0, 50))
    expect(reg.get('D')?.ids).toEqual(originalIds.slice(0, 50 * PAGE))
  })
})

describe('overlap test — 56 shared full pages + partials private to each conversation', () => {
  it('aliases the shared columns at refcount 2 and keeps each partial tail private', () => {
    const SHARED_PAGES = 56
    const pool = new PageColumnPool(60)
    const tokens = SHARED_PAGES * PAGE + 5 // 56 full pages + a 5-token partial
    const entry = makeEntry(pool, tokens) // 57 columns: 0..55 full, 56 partial
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: FLOOR })
    reg.register('E', entry)

    // Conversation B's prompt shares the full prefix and then diverges into a
    // new token; lookup may serve only the 56 FULL pages (896 tokens).
    const bPrompt = [...entry.ids, 7001, 7002, 7003, 7004]
    const m = lookupResidentPrefix(reg, ROOT, bPrompt)
    expect(m.entryId).toBe('E')
    expect(m.blocks).toBe(SHARED_PAGES)
    expect(m.tokens).toBe(SHARED_PAGES * PAGE)
    expect(m.columns).toEqual(entry.columns.slice(0, SHARED_PAGES))

    // Conversation B attaches the page-aligned prefix: full pages shared by
    // reference, no COW tail from the entry (page-aligned boundary).
    const b = new SequencePageTable(pool, PAGE)
    const added = b.attachPrefix(m.columns, null)
    expect(added).toHaveLength(SHARED_PAGES)
    expect(added).toEqual(m.columns.map((column, page) => ({ page, column })))

    // The shared columns are PHYSICALLY ALIASED: same indices, refcount 2.
    for (let p = 0; p < SHARED_PAGES; p++) {
      expect(b.columnOf(p)).toBe(entry.columns[p])
      expect(pool.liveRefCount(entry.columns[p])).toBe(2)
      expect(pool.isPooled(entry.columns[p])).toBe(true)
      expect(pool.stateOf(entry.columns[p])).toBe('referenced')
    }

    // B's continuation opens its own partial page 56 in a fresh private column.
    const next = b.ensureTokenRange(SHARED_PAGES * PAGE, 4)
    expect(next).toHaveLength(1)
    expect(next[0].page).toBe(SHARED_PAGES)
    const bTail = next[0].column
    const eTail = entry.columns[SHARED_PAGES]
    expect(bTail).not.toBe(eTail)

    // Each partial is private: entry tail refs 1 pooled; B tail refs 1 unpooled.
    expect(pool.liveRefCount(eTail)).toBe(1)
    expect(pool.isPooled(eTail)).toBe(true)
    expect(pool.liveRefCount(bTail)).toBe(1)
    expect(pool.isPooled(bTail)).toBe(false)
    expect(b.columnsSnapshot()).not.toContain(eTail)
    expect(reg.get('E')?.columns).toEqual(entry.columns)
    expect(reg.get('E')?.columns.length).toBe(SHARED_PAGES + 1)

    // 57 entry columns + 1 private B tail; 16 shared pages did not duplicate.
    expect(pool.counts()).toEqual({
      free: 60 - (SHARED_PAGES + 2),
      cold: 0,
      referenced: SHARED_PAGES + 2,
    })
  })
})

describe('lookupResidentPrefix — child entry sharing a parent prefix (§3.8)', () => {
  it('picks the longer child for prompts extending past the parent and the parent for its own prefix', () => {
    const pool = new PageColumnPool(40)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: FLOOR })
    const parent = makeEntry(pool, 4 * PAGE, 3000) // cols 0..3, tokens 64
    reg.register('P', parent)
    // Child: attach parent's 4 pages, add 2 private pages -> 6 pages / 96 tokens.
    const seq = new SequencePageTable(pool, PAGE)
    seq.attachPrefix(parent.columns, null)
    seq.ensurePages(6)
    const childColumns = seq.columnsSnapshot()
    for (const c of childColumns) { pool.markPooled(c); pool.retain(c) }
    for (const c of seq.dropMappings()) pool.release(c)
    const child = {
      ids: [...parent.ids, ...Array.from({ length: 2 * PAGE }, (_, i) => 6000 + i)],
      columns: childColumns,
    }
    reg.register('C', child)
    expect(childColumns.slice(0, 4)).toEqual(parent.columns)
    expect(childColumns.slice(4)).toEqual([4, 5])
    expect(pool.liveRefCount(0)).toBe(2)

    // Prompt extending the child: blocks 0..5 prove the child (6 blocks = 96 tokens).
    const longPrompt = [...child.ids, 7001, 7002]
    const mLong = lookupResidentPrefix(reg, ROOT, longPrompt)
    expect(mLong.entryId).toBe('C')
    expect(mLong.blocks).toBe(6)
    expect(mLong.tokens).toBe(6 * PAGE)
    expect(mLong.columns).toEqual(childColumns)
    expect(mLong.reason).toBe('prompt-exhausted')

    // Prompt of the parent's 4 pages: the parent is the first sufficient owner.
    const shortPrompt = [...parent.ids, 7001, 7002]
    const mShort = lookupResidentPrefix(reg, ROOT, shortPrompt)
    expect(mShort.entryId).toBe('P')
    expect(mShort.blocks).toBe(4)
    expect(mShort.tokens).toBe(4 * PAGE)
    expect(mShort.columns).toEqual(parent.columns)

    // Divergence right after the shared prefix: still stops at 4 blocks.
    const div = [...parent.ids, 999999, 7002]
    const mDiv = lookupResidentPrefix(reg, ROOT, div)
    expect(mDiv.blocks).toBe(4)
    expect(mDiv.columns).toEqual(parent.columns)
  })
})
