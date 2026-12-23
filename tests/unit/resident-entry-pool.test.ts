/**
 * UNIT TESTS — resident entry registry + §3.5 eviction
 * (docs/PAGING_PLAN.md §3.5).
 *
 * Pins the eviction contract headlessly:
 *   - registration adopts entry-owned columns (pooled, one live reference);
 *   - eviction truncates entries from the TAIL, one logical page at a time,
 *     and leaves every surviving entry a valid page-aligned prefix (no holes);
 *   - the floor (default RESIDENT_ENTRY_FLOOR_PAGES = 4, configurable) is
 *     never crossed;
 *   - columns with an external live reference (a live attached sequence) or
 *     pinned columns are never reclaimed; when nothing can be freed,
 *     PageColumnPool.alloc() returns null rather than throwing;
 *   - victim order is cost-aware: fewest reclaimable tail pages first, then
 *     last-attach LRU — a large entry survives repeated touches of a small
 *     one (Mutation: switching victim order to plain LRU truncates the large
 *     entry first and fails that test);
 *   - the pool's reclaimer hook fires only after free and cold are exhausted
 *     and retries once when it freed something.
 */

import { describe, expect, it } from 'vitest'
import { PageColumnPool } from '../../src/zero-tvm/page-column-pool.js'
import { SequencePageTable } from '../../src/zero-tvm/sequence-page-table.js'
import {
  RESIDENT_ENTRY_FLOOR_PAGES, ResidentEntryPool,
} from '../../src/zero-tvm/resident-entry-pool.js'

const PAGE = 16

/** Mirror DecodeEngine.captureEntry: allocate `tokens` pages through a
 *  SequencePageTable, hand every column to the entry (extra live reference +
 *  pooled), then drop the sequence's own mapping. */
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

describe('ResidentEntryPool registration', () => {
  it('adopts entry-owned columns and tracks last-attach ticks', () => {
    const pool = new PageColumnPool(12)
    const entry = makeEntry(pool, 37) // 2 full pages + 5-token tail = 3 pages
    expect(pool.counts()).toEqual({ free: 9, cold: 0, referenced: 3 })
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE })
    expect(reg.floorPages).toBe(RESIDENT_ENTRY_FLOOR_PAGES)

    const rec = reg.register('a', entry)
    expect(rec).toMatchObject({ id: 'a', lastUsed: 1, insertedAt: 1 })
    expect(rec.ids).toEqual(entry.ids)
    expect(rec.columns).toEqual([0, 1, 2])
    expect(reg.size).toBe(1)
    expect(reg.ids()).toEqual(['a'])
    // Columns stay entry-owned: one live reference, pooled.
    for (const c of entry.columns) {
      expect(pool.liveRefCount(c)).toBe(1)
      expect(pool.isPooled(c)).toBe(true)
      expect(pool.stateOf(c)).toBe('referenced')
    }

    expect(reg.touch('a')).toBe(2)
    expect(reg.get('a')?.lastUsed).toBe(2)
    expect(reg.get('missing')).toBeUndefined()
    expect(() => reg.touch('missing')).toThrow(/unknown entry/)
    // get returns a copy: mutating it does not change the registry.
    const view = reg.get('a')!
    ;(view.columns as number[]).push(99)
    expect(reg.get('a')?.columns).toEqual([0, 1, 2])
  })

  it('rejects malformed entries, non-referenced or unpooled columns and double ownership', () => {
    const pool = new PageColumnPool(8)
    const entry = makeEntry(pool, 20) // 20 tokens → 2 pages, ascending columns 0,1
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE })
    expect(() => new ResidentEntryPool({ pool, pageSize: 0 })).toThrow(/pageSize/)
    expect(() => new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 0 })).toThrow(/floorPages/)
    expect(() => reg.register('', entry)).toThrow(/non-empty string/)
    expect(() => reg.register('x', { ids: [], columns: [] })).toThrow(/non-empty/)
    expect(() => reg.register('x', { ids: [1, -2], columns: [entry.columns[0]] })).toThrow(RangeError)
    // 17 tokens need 2 pages; only one column supplied.
    expect(() => reg.register('x', { ids: Array.from({ length: 17 }, (_, i) => i), columns: [entry.columns[0]] }))
      .toThrow(/need 2 page-column/)
    // Duplicate column inside one entry.
    expect(() => reg.register('x', {
      ids: Array.from({ length: 17 }, (_, i) => i),
      columns: [entry.columns[0], entry.columns[0]],
    })).toThrow(/more than once/)
    // Out of range.
    expect(() => reg.register('x', { ids: [1], columns: [99] })).toThrow(RangeError)
    // A free column owns nothing.
    const freeCol = pool.alloc()!
    pool.release(freeCol)
    expect(() => reg.register('x', { ids: [1], columns: [freeCol] })).toThrow(/live reference/)
    // A cold (pooled, zero-reference) column is not an entry column either.
    const coldPool = new PageColumnPool(2)
    const coldCol = coldPool.alloc()!
    coldPool.markPooled(coldCol)
    coldPool.release(coldCol)
    const coldReg = new ResidentEntryPool({ pool: coldPool, pageSize: PAGE })
    expect(() => coldReg.register('x', { ids: [1], columns: [coldCol] })).toThrow(/is cold/)

    // An unpooled live sequence column is NOT an entry column: refusing it
    // keeps the sequence's later release from sending it COLD while an entry
    // still names it.
    const seqPool = new PageColumnPool(4)
    const seq = new SequencePageTable(seqPool, PAGE)
    seq.ensurePages(1) // col 0: referenced, unpooled, one ref
    const seqReg = new ResidentEntryPool({ pool: seqPool, pageSize: PAGE })
    expect(() => seqReg.register('s', { ids: [1], columns: [0] })).toThrow(/not pooled/)
    expect(seqPool.isPooled(0)).toBe(false)
    expect(seqPool.counts()).toEqual({ free: 3, cold: 0, referenced: 1 })
    expect(seqReg.size).toBe(0)

    reg.register('a', entry)
    expect(() => reg.register('a', entry)).toThrow(/already registered/)
    // Re-registering the same columns without a fresh live reference is refused:
    // the column holds one reference, one owner already (needs priorOwners + 1).
    expect(() => reg.register('b', { ids: [7], columns: [entry.columns[0]] }))
      .toThrow(/needs its own reference/)
    expect(reg.size).toBe(1)
  })
})

/** Mirror an attached extension + captureEntry (§3.8): attach `sharePages`
 *  full columns of `parent`, allocate `extraPages` private pages, then give the
 *  child entry one live reference per mapped column and drop the sequence's.
 *  Shared columns end with parent ref + child ref = 2; private columns 1. */
const childEntry = (
  pool: PageColumnPool, parent: { ids: readonly number[]; columns: readonly number[] },
  sharePages: number, extraPages: number, base = 5000,
) => {
  const seq = new SequencePageTable(pool, PAGE)
  seq.attachPrefix(parent.columns.slice(0, sharePages), null)
  seq.ensurePages(sharePages + extraPages)
  const columns = seq.columnsSnapshot()
  for (const c of columns) {
    pool.markPooled(c)
    pool.retain(c)
  }
  for (const c of seq.dropMappings()) pool.release(c)
  const ids = [
    ...parent.ids.slice(0, sharePages * PAGE),
    ...Array.from({ length: extraPages * PAGE }, (_, i) => base + i),
  ]
  return { ids, columns }
}

describe('ResidentEntryPool shared columns (§3.8 live entry capture)', () => {
  it('registers a child captured from an attached parent; each holds its own ref', () => {
    const pool = new PageColumnPool(12)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    const parent = makeEntry(pool, 4 * PAGE) // cols 0..3, refs 1
    reg.register('P', parent)
    const child = childEntry(pool, parent, 4, 2) // shared 0..3 + private 4,5
    expect(child.columns).toEqual([0, 1, 2, 3, 4, 5])
    const rec = reg.register('C', child)
    expect(rec.ids).toEqual(child.ids)
    expect(rec.columns).toEqual(child.columns)
    for (let c = 0; c < 4; c++) {
      expect(pool.liveRefCount(c)).toBe(2)
      expect(pool.isPooled(c)).toBe(true)
      expect(pool.stateOf(c)).toBe('referenced')
    }
    for (const c of [4, 5]) {
      expect(pool.liveRefCount(c)).toBe(1)
      expect(pool.isPooled(c)).toBe(true)
    }
    expect(pool.counts()).toEqual({ free: 6, cold: 0, referenced: 6 })
    expect(reg.get('P')?.columns).toEqual([0, 1, 2, 3])
    expect(reg.get('C')?.columns).toEqual([0, 1, 2, 3, 4, 5])
  })

  it('evicts private tails only and never drops a shared prefix column', () => {
    const pool = new PageColumnPool(12)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    const parent = makeEntry(pool, 6 * PAGE) // cols 0..5, refs 1
    reg.register('P', parent)
    // Child shares P's first 4 columns; its own cols are 6,7 (allocated after P).
    const child = childEntry(pool, parent, 4, 2)
    expect(child.columns).toEqual([0, 1, 2, 3, 6, 7])
    reg.register('C', child)
    // P exclusive tail: 5,4 (stops at shared 3). C exclusive tail: 7,6 (stops at shared 3).
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 8 })

    // Cost-aware + LRU: P (older, same private tail 2) goes first: drops 5,4;
    // then C drops 7,6; both reach the 4-page shared prefix and stop.
    expect(reg.reclaim(10)).toBe(4)
    expect(reg.reclaim(1)).toBe(0)
    expect(reg.get('P')?.columns).toEqual([0, 1, 2, 3])
    expect(reg.get('C')?.columns).toEqual([0, 1, 2, 3])
    expect(reg.get('P')?.ids.length).toBe(4 * PAGE)
    expect(reg.get('C')?.ids.length).toBe(4 * PAGE)
    for (let c = 0; c < 4; c++) {
      expect(pool.liveRefCount(c)).toBe(2)
      expect(pool.isPooled(c)).toBe(true)
      expect(pool.stateOf(c)).toBe('referenced')
    }
    // Shared columns sit BELOW the floor-eligible tail and stay referenced;
    // dropped private columns are FREE.
    expect(pool.counts()).toEqual({ free: 8, cold: 0, referenced: 4 })
  })

  it('truncate stops at a shared tail column (no hole)', () => {
    const pool = new PageColumnPool(12)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    const parent = makeEntry(pool, 4 * PAGE)
    reg.register('P', parent)
    const child = childEntry(pool, parent, 4, 2)
    reg.register('C', child)
    // Dropping the 2 private pages works; the next request stops at shared col 3.
    expect(reg.truncate('C', 4)).toBe(2)
    expect(reg.truncate('C', 3)).toBe(0)
    expect(reg.get('C')?.columns).toEqual([0, 1, 2, 3])
    expect(pool.liveRefCount(3)).toBe(2)
    expect(reg.get('P')?.columns).toEqual([0, 1, 2, 3])
  })
})

describe('ResidentEntryPool truncation + floor', () => {
  it('truncates tail-first into a page-aligned prefix and never punches a hole', () => {
    const pool = new PageColumnPool(10)
    const entry = makeEntry(pool, 5 * PAGE + 5) // 5 full pages + 5-token tail = 6 pages
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    reg.register('big', entry)
    const original = reg.get('big')!

    // Dropping the partial tail page turns the entry into its 5*PAGE-token prefix.
    expect(reg.reclaim(1)).toBe(1)
    let cur = reg.get('big')!
    expect(cur.columns).toEqual([0, 1, 2, 3, 4])
    expect(cur.ids.length).toBe(5 * PAGE)
    expect(cur.ids).toEqual(original.ids.slice(0, 5 * PAGE))
    expect(pool.stateOf(5)).toBe('free')
    expect(pool.counts()).toEqual({ free: 5, cold: 0, referenced: 5 })

    // Demand three more: all come off the tail, never the middle.
    expect(reg.reclaim(3)).toBe(3)
    cur = reg.get('big')!
    expect(cur.columns).toEqual(original.columns.slice(0, 2))
    expect(cur.columns).toEqual([0, 1])
    expect(cur.ids).toEqual(original.ids.slice(0, 2 * PAGE))
    expect(reg.reclaim(1)).toBe(0) // at the 2-page floor
    expect(reg.get('big')?.columns).toEqual([0, 1])
    // Explicit truncation below the floor refuses without changing anything.
    expect(() => reg.truncate('big', 1)).toThrow(/below the 2-page floor/)
    expect(reg.get('big')?.ids).toEqual(original.ids.slice(0, 2 * PAGE))
    expect(pool.counts()).toEqual({ free: 8, cold: 0, referenced: 2 })
  })

  it('refuses truncation below the floor and reports 0 instead of shrinking further', () => {
    const pool = new PageColumnPool(8)
    const entry = makeEntry(pool, 6 * PAGE) // 6 pages
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE }) // default floor 4
    reg.register('e', entry)
    expect(() => reg.truncate('e', 3)).toThrow(/below the 4-page floor/)
    expect(() => reg.truncate('e', 7)).toThrow(/exceeds the 6 mapped page/)
    expect(() => reg.truncate('e', -1)).toThrow(RangeError)
    expect(reg.truncate('e', 5)).toBe(1)
    expect(reg.get('e')?.ids.length).toBe(5 * PAGE)
    // reclaim() can drop the remaining excess page but stops at the floor.
    expect(reg.reclaim(10)).toBe(1)
    expect(reg.get('e')?.columns.length).toBe(4)
    expect(reg.get('e')?.ids.length).toBe(4 * PAGE)
    expect(reg.reclaim(1)).toBe(0)
    expect(reg.get('e')?.columns.length).toBe(4)
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 4 })
  })

  it('never reclaims pinned tail columns', () => {
    const pool = new PageColumnPool(6)
    const entry = makeEntry(pool, 6 * PAGE) // 6 pages [0..5]
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    reg.register('e', entry)
    pool.pin(5)
    expect(reg.reclaim(1)).toBe(0)
    expect(reg.get('e')?.columns.length).toBe(6)
    pool.unpin(5)
    expect(reg.reclaim(1)).toBe(1)
    expect(reg.get('e')?.columns).toEqual([0, 1, 2, 3, 4])
  })
})

describe('ResidentEntryPool with a live attached sequence (plan §3.5 verify)', () => {
  it('never reclaims the live sequence\'s columns; alloc returns null rather than throwing', () => {
    const pool = new PageColumnPool(10)
    const entry = makeEntry(pool, 5 * PAGE + 5) // 6 pages: cols 0..5
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 4 })
    reg.register('conv', entry)

    // Simulate attachEntry: share the 5 full pages by reference + one private
    // COW tail column (the concrete §3.4 attach shape).
    const live = new SequencePageTable(pool, PAGE)
    const added = live.attachPrefix(entry.columns.slice(0, 5), entry.columns[5])
    const privateTail = added[added.length - 1].column
    expect(privateTail).toBe(6)
    expect(pool.liveRefCount(0)).toBe(2) // entry + live sequence
    expect(pool.liveRefCount(5)).toBe(1) // entry's partial tail is not shared
    expect(pool.counts()).toEqual({ free: 3, cold: 0, referenced: 7 })

    // Demand more columns than exist, holding each allocation (a growing
    // private extension). Free cols 7,8,9 go first; then the reclaimer may
    // drop the entry's UNSHARED tail page (col 5) only; the shared pages stay.
    const held: number[] = []
    let col: number | null
    while ((col = pool.alloc()) !== null) held.push(col)
    expect(held).toEqual([7, 8, 9, 5])
    expect(held).not.toContain(0)
    expect(held).not.toContain(4)

    // Entry truncated to its first 5 pages, valid prefix; tail page gone.
    const cur = reg.get('conv')!
    expect(cur.columns).toEqual([0, 1, 2, 3, 4])
    expect(cur.ids.length).toBe(5 * PAGE)
    expect(cur.ids).toEqual(entry.ids.slice(0, 5 * PAGE))

    // The live sequence still maps its shared pages + private tail untouched.
    expect(live.columnsSnapshot()).toEqual([0, 1, 2, 3, 4, privateTail])
    for (const c of [0, 1, 2, 3, 4]) {
      expect(pool.liveRefCount(c)).toBe(2)
      expect(pool.stateOf(c)).toBe('referenced')
    }
    // Every surviving entry column list is a contiguous prefix; no holes.
    expect(cur.columns).toEqual(entry.columns.slice(0, cur.columns.length))
    // Nothing is free, and every pool column is in exactly one state.
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 10 })
  })
})

describe('ResidentEntryPool cost-aware victim order', () => {
  it('a large entry survives repeated touches of a small one (plain LRU would pick it)', () => {
    const pool = new PageColumnPool(40)
    const large = makeEntry(pool, 24 * PAGE) // cols 0..23
    const small = makeEntry(pool, 12 * PAGE) // cols 24..35
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 4 })
    reg.register('large', large)
    reg.register('small', small)
    // Fill the remaining 4 free columns so every new demand hits the reclaimer.
    const held: number[] = []
    for (let i = 0; i < 4; i++) held.push(pool.alloc()!)
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 40 })

    // Six touch+demand cycles: the small entry is touched each time (newest
    // lastUsed), while the large entry is never touched — plain LRU would
    // truncate the large entry first; the cost-aware order drains the small
    // entry's reclaimable tail instead.
    for (let i = 0; i < 6; i++) {
      reg.touch('small')
      const c = pool.alloc()
      expect(c).not.toBeNull()
      held.push(c!)
    }
    const bigRec = reg.get('large')!
    const smRec = reg.get('small')!
    expect(smRec.lastUsed).toBeGreaterThan(bigRec.lastUsed) // LRU would pick large
    expect(bigRec.columns).toEqual(large.columns) // untouched: huge survives whole
    expect(bigRec.ids).toEqual(large.ids)
    expect(smRec.columns).toEqual(small.columns.slice(0, 6)) // 12 -> 6 pages
    expect(smRec.ids).toEqual(small.ids.slice(0, 6 * PAGE))
    expect(held.slice(4)).toEqual([35, 34, 33, 32, 31, 30])
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 40 })

    // The small entry hits the 4-page floor after two more cycles; only then
    // does the large entry give its tail (one page), never more than needed.
    for (let i = 0; i < 2; i++) {
      reg.touch('small')
      expect(pool.alloc()).not.toBeNull()
    }
    expect(reg.get('small')?.columns.length).toBe(4)
    expect(reg.get('large')?.columns.length).toBe(24)
    reg.touch('small')
    expect(pool.alloc()).not.toBeNull()
    expect(reg.get('small')?.columns.length).toBe(4) // at floor, untouched
    expect(reg.get('large')?.columns).toEqual(large.columns.slice(0, 23))
    expect(reg.get('large')?.ids.length).toBe(23 * PAGE)
    // Both survivors are still contiguous prefixes of their original columns.
    expect(reg.get('small')?.columns).toEqual(small.columns.slice(0, 4))
    expect(reg.get('large')?.columns).toEqual(large.columns.slice(0, 23))
  })

  it('breaks reclaimable-size ties by last-attach LRU', () => {
    const pool = new PageColumnPool(16)
    const a = makeEntry(pool, 6 * PAGE) // cols 0..5
    const b = makeEntry(pool, 6 * PAGE) // cols 6..11
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 4 })
    reg.register('a', a)
    reg.register('b', b)
    reg.touch('a') // a is newer; b is LRU among equal reclaimable sizes (2 each)
    expect(reg.reclaim(1)).toBe(1)
    expect(reg.get('b')?.columns.length).toBe(5)
    expect(reg.get('a')?.columns.length).toBe(6)
  })
})

describe('PageColumnPool reclaimer hook (§3.5 wiring)', () => {
  it('owns the pool reclaimer exclusively and releases it on dispose', () => {
    const pool = new PageColumnPool(6)
    const entry = makeEntry(pool, 6 * PAGE) // fills the pool: 6 pages [0..5]
    const first = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    first.register('e', entry)
    // A second registry cannot silently steal the reclaimer slot.
    expect(() => new ResidentEntryPool({ pool, pageSize: PAGE })).toThrow(/already installed/)
    // dispose() is idempotent and stops automatic eviction.
    first.dispose()
    first.dispose()
    expect(pool.alloc()).toBeNull()
    expect(first.get('e')?.columns.length).toBe(6)
    // With the slot free another registry can install itself; manual reclaim
    // on the first registry still works.
    const second = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    expect(second.size).toBe(0)
    expect(first.reclaim(1)).toBe(1)
    expect(first.get('e')?.columns.length).toBe(5)
    expect(pool.alloc()).not.toBeNull()
  })

  it('an alloc() made from inside the reclaimer returns null instead of recursing', () => {
    const pool = new PageColumnPool(1)
    const only = pool.alloc()!
    let inner: number | null | undefined
    let calls = 0
    pool.setReclaimer(() => {
      calls++
      inner = pool.alloc()
      return 0
    })
    expect(pool.alloc()).toBeNull()
    expect(calls).toBe(1)
    expect(inner).toBeNull()
    expect(pool.liveRefCount(only)).toBe(1)
  })

  it('a release sink receives dropped tail columns and defers the pool release (§3.6 wiring)', () => {
    const pool = new PageColumnPool(6)
    const entry = makeEntry(pool, 6 * PAGE) // fills all 6 columns
    const sunk: number[][] = []
    const reg = new ResidentEntryPool({
      pool, pageSize: PAGE, floorPages: 2,
      release: (cols) => sunk.push([...cols]),
    })
    reg.register('e', entry)
    expect(reg.reclaim(1)).toBe(1)
    expect(sunk).toEqual([[5]])
    const cur = reg.get('e')!
    expect(cur.columns).toEqual([0, 1, 2, 3, 4])
    expect(cur.ids.length).toBe(5 * PAGE)
    // Not freed yet: the dropped column keeps its pool reference, so alloc()
    // cannot hand it out while GPU work may still read it. Ownership is
    // already dropped (unpooled) so a stale entry naming it is refused.
    expect(pool.stateOf(5)).toBe('referenced')
    expect(pool.liveRefCount(5)).toBe(1)
    expect(pool.isPooled(5)).toBe(false)
    expect(() => reg.register('stale', { ids: entry.ids.slice(5 * PAGE, 6 * PAGE), columns: [5] }))
      .toThrow(/not pooled/)
    // Deferred completion: the sink's caller releases it -> FREE (unpooled);
    // alloc reclaims it.
    pool.release(5)
    expect(pool.stateOf(5)).toBe('free')
    expect(pool.alloc()).toBe(5)
  })

  it('calls the reclaimer only when free and cold are exhausted and retries once', () => {
    const pool = new PageColumnPool(2)
    const first = pool.alloc()!
    const second = pool.alloc()!
    let calls = 0
    let freed = 0
    pool.setReclaimer(() => {
      calls++
      if (freed === 0) return 0
      freed = 0
      pool.release(first)
      return 1
    })
    // Both columns are referenced (not free/cold): exhaustion asks once.
    expect(pool.alloc()).toBeNull()
    expect(calls).toBe(1)
    // Reclaimer frees a column and reports 1 → alloc retries and hands it out.
    freed = 1
    expect(pool.alloc()).toBe(first)
    expect(calls).toBe(2)
    expect(pool.liveRefCount(first)).toBe(1)
    // No reclaimer call while a free column exists: release the other one.
    pool.release(second)
    expect(pool.alloc()).toBe(second)
    expect(calls).toBe(2)
  })

  it('prefers cold columns over invoking the reclaimer', () => {
    const pool = new PageColumnPool(2)
    const a = pool.alloc()!
    const b = pool.alloc()!
    pool.markPooled(b)
    pool.release(b) // COLD, reclaimable without eviction
    let calls = 0
    pool.setReclaimer(() => { calls++; return 0 })
    expect(pool.alloc()).toBe(b)
    expect(calls).toBe(0)
    // Now only the referenced a remains: exhaustion asks the reclaimer.
    expect(pool.alloc()).toBeNull()
    expect(calls).toBe(1)
    expect(pool.liveRefCount(a)).toBe(1)
  })
})

describe('ResidentEntryPool unregister (§3.9 whole-entry removal)', () => {
  it('releases shared refs for the parent and frees the child\'s sole-owner columns', () => {
    const pool = new PageColumnPool(12)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    const parent = makeEntry(pool, 6 * PAGE) // cols 0..5
    reg.register('P', parent)
    const child = childEntry(pool, parent, 4, 2) // shared 0..3 + private 6,7
    reg.register('C', child)

    // Remove the parent: its private cols 4,5 (sole owner) free; shared 0..3
    // stay referenced+pooled for the child with refs 1.
    expect(reg.unregister('P')).toBe(6)
    expect(reg.get('P')).toBeUndefined()
    expect(reg.size).toBe(1)
    for (let c = 0; c < 4; c++) {
      expect(pool.liveRefCount(c)).toBe(1)
      expect(pool.isPooled(c)).toBe(true)
      expect(pool.stateOf(c)).toBe('referenced')
    }
    expect(pool.stateOf(4)).toBe('free')
    expect(pool.stateOf(5)).toBe('free')
    expect(pool.stateOf(6)).toBe('referenced')
    expect(pool.stateOf(7)).toBe('referenced')
    expect(pool.counts()).toEqual({ free: 6, cold: 0, referenced: 6 })

    // Remove the child: every remaining column is sole-owner refs 1 -> FREE.
    expect(reg.unregister('C')).toBe(6)
    expect(reg.size).toBe(0)
    expect(reg.ids()).toEqual([])
    expect(pool.counts()).toEqual({ free: 12, cold: 0, referenced: 0 })
    expect(() => reg.unregister('C')).toThrow(/unknown entry/)
  })

  it('defers sole-owner last-reference columns to the release sink', () => {
    const pool = new PageColumnPool(6)
    const entry = makeEntry(pool, 4 * PAGE) // cols 0..3
    const sunk: number[][] = []
    const reg = new ResidentEntryPool({
      pool, pageSize: PAGE, floorPages: 2,
      release: (cols) => sunk.push([...cols]),
    })
    reg.register('e', entry)
    expect(reg.unregister('e')).toBe(4)
    expect(reg.size).toBe(0)
    expect(sunk).toEqual([[0], [1], [2], [3]])
    for (let c = 0; c < 4; c++) {
      // Not freed yet: GPU may still read it; pooled cleared so the sink's
      // release goes straight to FREE.
      expect(pool.stateOf(c)).toBe('referenced')
      expect(pool.liveRefCount(c)).toBe(1)
      expect(pool.isPooled(c)).toBe(false)
    }
    for (let c = 0; c < 4; c++) pool.release(c)
    expect(pool.counts()).toEqual({ free: 6, cold: 0, referenced: 0 })
  })

  it('leaves an attached sequence\'s reference intact when its entry is unregistered', () => {
    const pool = new PageColumnPool(8)
    const reg = new ResidentEntryPool({ pool, pageSize: PAGE, floorPages: 2 })
    const entry = makeEntry(pool, 4 * PAGE) // cols 0..3, refs 1
    reg.register('P', entry)
    const seq = new SequencePageTable(pool, PAGE)
    seq.attachPrefix(entry.columns, null) // retains -> refs 2
    expect(pool.liveRefCount(0)).toBe(2)

    // No other owner / no sink: sole-owner refs 2 means releasing the entry's
    // reference leaves the sequence's reference intact, pooled cleared.
    expect(reg.unregister('P')).toBe(4)
    for (let c = 0; c < 4; c++) {
      expect(pool.stateOf(c)).toBe('referenced')
      expect(pool.liveRefCount(c)).toBe(1)
      expect(pool.isPooled(c)).toBe(false)
    }
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 4 })
    for (const c of seq.dropMappings()) pool.release(c)
    expect(pool.counts()).toEqual({ free: 8, cold: 0, referenced: 0 })
  })
})
