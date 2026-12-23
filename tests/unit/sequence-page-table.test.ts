/**
 * UNIT TESTS — per-sequence page table + deferred column releases
 * (docs/PAGING_PLAN.md §3.3).
 *
 * SequencePageTable: lazy allocation of logical pages from the pool as pages
 * are first touched, idempotent on replays, atomic when the pool cannot
 * satisfy a request, and the adoptPermutation test seam keeps pool accounting
 * consistent (every pool column referenced exactly once).
 *
 * DeferredReleases: the §3.3 ordering rule — a column freed while submits that
 * may still read it are in flight must not return to the pool until completion
 * through those submits is observed. Removing the generation check (releasing
 * immediately) breaks the integration test at the end: the second sequence
 * would be handed a column the first sequence's in-flight submit still reads.
 *
 * §3.4 attach: `attachPrefix` maps a resident entry's full pages through
 * `pool.retain` (one additional reference each) and allocates ONE private
 * column for its partial tail page — the copy-on-write destination the engine
 * copies the entry's tail bytes into. The entry's tail column is never
 * retained or referenced by the attaching sequence, so the entry's bytes stay
 * intact for the next attacher; `dropMappings` hands the sequence's columns
 * back to the caller to release.
 */

import { describe, expect, it } from 'vitest'
import { PageColumnPool } from '../../src/zero-tvm/page-column-pool.js'
import { DeferredReleases, SequencePageTable } from '../../src/zero-tvm/sequence-page-table.js'

const PAGE = 16

describe('SequencePageTable mapping', () => {
  it('allocates pages lazily in logical order and skips already-mapped pages on replay', () => {
    const pool = new PageColumnPool(6)
    const t = new SequencePageTable(pool, PAGE)
    expect(t.pageCount).toBe(0)

    expect(t.ensurePosition(0)).toEqual([{ page: 0, column: 0 }])
    expect(t.pageCount).toBe(1)
    expect(t.ensurePosition(9)).toEqual([]) // still page 0
    expect(t.ensurePosition(PAGE - 1)).toEqual([])
    expect(t.ensurePosition(PAGE)).toEqual([{ page: 1, column: 1 }])
    expect(t.pageCount).toBe(2)

    // Replay from zero is idempotent: columns stay mapped, nothing reallocated.
    expect(t.ensurePosition(0)).toEqual([])
    expect(t.ensurePosition(PAGE)).toEqual([])
    expect(t.columnOf(0)).toBe(0)
    expect(t.columnOf(1)).toBe(1)
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 2 })
  })

  it('covers token ranges from the LAST token in the range', () => {
    const t = new SequencePageTable(new PageColumnPool(8), PAGE)
    // 88 tokens = 6 pages of 16 (ceil(88/16)).
    const added = t.ensureTokenRange(0, 88)
    expect(added.map((a) => a.page)).toEqual([0, 1, 2, 3, 4, 5])
    expect(added.map((a) => a.column)).toEqual([0, 1, 2, 3, 4, 5])
    // Growing the range only allocates the missing tail.
    expect(t.ensureTokenRange(0, 88)).toEqual([])
    expect(t.ensureTokenRange(80, 20)).toEqual([{ page: 6, column: 6 }])
    // A range entirely inside the mapped prefix (page 5 extra slots) allocates none.
    expect(t.ensureTokenRange(80, 16)).toEqual([])
    // Empty range touches nothing.
    expect(t.ensureTokenRange(500, 0)).toEqual([])
    expect(t.pageCount).toBe(7)
  })

  it('a range starting mid-sequence fills every page from 0', () => {
    const t = new SequencePageTable(new PageColumnPool(6), PAGE)
    // [30, 32) ends in page 1 → pages 0 and 1 must both exist before any write.
    expect(t.ensureTokenRange(30, 2)).toEqual([
      { page: 0, column: 0 },
      { page: 1, column: 1 },
    ])
  })

  it('follows the pool allocation order (descending → high columns first)', () => {
    const pool = new PageColumnPool(6, 'descending')
    const t = new SequencePageTable(pool, PAGE)
    expect(t.ensurePages(3)).toEqual([
      { page: 0, column: 5 },
      { page: 1, column: 4 },
      { page: 2, column: 3 },
    ])
    expect(t.columnOf(0)).toBe(5)
    expect(t.columnsSnapshot()).toEqual([5, 4, 3])
  })

  it('rejects invalid arguments and out-of-pool requests without touching the pool', () => {
    const pool = new PageColumnPool(4)
    const t = new SequencePageTable(pool, PAGE)
    expect(() => new SequencePageTable(pool, 0)).toThrow(/pageSize/)
    expect(() => new SequencePageTable(pool, 1.5)).toThrow(/pageSize/)
    expect(() => t.pageOf(-1)).toThrow(RangeError)
    expect(() => t.pageOf(1.5)).toThrow(RangeError)
    expect(() => t.ensurePages(-1)).toThrow(RangeError)
    expect(() => t.ensurePages(5)).toThrow(/capacity/)
    expect(() => t.ensureTokenRange(-1, 1)).toThrow(RangeError)
    expect(() => t.ensureTokenRange(0, -1)).toThrow(RangeError)
    expect(() => t.columnOf(0)).toThrow(/not mapped/)
    expect(t.pageCount).toBe(0)
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 0 })
  })

  it('is atomic on exhaustion: a failed ensure releases its partial allocation', () => {
    const pool = new PageColumnPool(4)
    const a = new SequencePageTable(pool, PAGE)
    const b = new SequencePageTable(pool, PAGE)
    expect(a.ensurePages(3).map((x) => x.column)).toEqual([0, 1, 2])
    expect(pool.counts()).toEqual({ free: 1, cold: 0, referenced: 3 })

    // b needs 2 pages: gets column 3, then the pool is empty.
    expect(() => b.ensurePages(2)).toThrow(/pool exhausted/)
    expect(b.pageCount).toBe(0) // rolled back: no half-mapped table
    expect(pool.counts()).toEqual({ free: 1, cold: 0, referenced: 3 })
    expect(a.pageCount).toBe(3) // a untouched

    // The released column is reusable; a failed request leaked nothing.
    expect(b.ensurePages(1)).toEqual([{ page: 0, column: 3 }])
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 4 })
  })
})

describe('SequencePageTable.adoptPermutation (setPageTable seam)', () => {
  it('maps all pages to a permutation of every pool column and marks each referenced', () => {
    const pool = new PageColumnPool(4)
    const t = new SequencePageTable(pool, PAGE)
    t.adoptPermutation([2, 0, 3, 1])
    expect(t.pageCount).toBe(4)
    expect(t.columnsSnapshot()).toEqual([2, 0, 3, 1])
    expect(t.columnOf(1)).toBe(0)
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 4 })
    // Every logical page is already mapped: the running engine writes no entries.
    expect(t.ensurePages(4)).toEqual([])
    expect(t.ensurePosition(63)).toEqual([])
  })

  it('refuses non-permutations and already-mapped tables without consuming the pool', () => {
    const pool = new PageColumnPool(3)
    const t = new SequencePageTable(pool, PAGE)
    expect(() => t.adoptPermutation([0, 1])).toThrow(/expected 3 entries/)
    expect(() => t.adoptPermutation([0, 0, 1])).toThrow(/more than once/)
    expect(() => t.adoptPermutation([0, 1, 3])).toThrow(/outside/)
    expect(() => t.adoptPermutation([0, 1, -1])).toThrow(/outside/)
    expect(() => t.adoptPermutation([0, 1.5, 2])).toThrow(/outside/)
    expect(t.pageCount).toBe(0)
    expect(pool.counts()).toEqual({ free: 3, cold: 0, referenced: 0 })

    t.ensurePages(1)
    expect(() => t.adoptPermutation([0, 1, 2])).toThrow(/already mapped/)
    expect(t.pageCount).toBe(1)
    expect(pool.counts()).toEqual({ free: 2, cold: 0, referenced: 1 })
  })
})

describe('DeferredReleases (ordering rule)', () => {
  it('releases immediately when no submit has been issued', () => {
    const pool = new PageColumnPool(2)
    const q = new DeferredReleases(pool)
    const a = pool.alloc()!
    q.release([a])
    expect(pool.stateOf(a)).toBe('free')
    expect(q.pendingCount).toBe(0)
  })

  it('holds frees until completion through the submits that could reference them', () => {
    const pool = new PageColumnPool(2)
    const q = new DeferredReleases(pool)
    const a = pool.alloc()!
    expect(q.noteSubmit()).toBe(1)
    expect(q.noteSubmit()).toBe(2)
    q.release([a]) // tagged after=2
    expect(q.pendingCount).toBe(1)
    expect(pool.stateOf(a)).toBe('referenced') // NOT freed while 1..2 are in flight

    // Completion of submit 1 proves nothing about submit 2.
    expect(q.noteCompleted(1)).toBe(0)
    expect(pool.stateOf(a)).toBe('referenced')
    // Completion through submit 2 proves every possible reader finished.
    expect(q.noteCompleted(2)).toBe(1)
    expect(pool.stateOf(a)).toBe('free')
    expect(q.pendingCount).toBe(0)
    // Monotonic confirmation: an older completion cannot lower it.
    expect(q.noteCompleted(1)).toBe(0)
    expect(q.confirmedSubmit).toBe(2)
  })

  it('drains only the batches whose guard submit has completed', () => {
    const pool = new PageColumnPool(4)
    const q = new DeferredReleases(pool)
    const cols = [pool.alloc()!, pool.alloc()!, pool.alloc()!, pool.alloc()!]
    q.noteSubmit() // 1
    q.release([cols[0]]) // after=1
    q.noteSubmit() // 2
    q.release([cols[1], cols[2]]) // after=2
    q.noteSubmit() // 3
    q.release([cols[3]]) // after=3
    expect(q.pendingCount).toBe(4)

    expect(q.noteCompleted(1)).toBe(1)
    expect(pool.stateOf(cols[0])).toBe('free')
    expect(pool.stateOf(cols[1])).toBe('referenced')
    expect(q.pendingCount).toBe(3)

    expect(q.noteCompleted(2)).toBe(2)
    expect(pool.stateOf(cols[1])).toBe('free')
    expect(pool.stateOf(cols[2])).toBe('free')
    expect(pool.stateOf(cols[3])).toBe('referenced')
    expect(q.pendingCount).toBe(1)

    // Default: every submit issued so far.
    expect(q.noteCompleted()).toBe(1)
    expect(pool.stateOf(cols[3])).toBe('free')
    expect(q.pendingCount).toBe(0)
    expect(q.issuedSubmits).toBe(3)
    expect(q.confirmedSubmit).toBe(3)
  })

  it('rejects bad columns and impossible completion ordinals', () => {
    const pool = new PageColumnPool(2)
    const q = new DeferredReleases(pool)
    expect(() => q.release([2])).toThrow(RangeError)
    expect(() => q.release([-1])).toThrow(RangeError)
    expect(() => q.noteCompleted(1)).toThrow(RangeError) // no submit issued yet
    q.noteSubmit()
    expect(() => q.noteCompleted(2)).toThrow(RangeError)
    expect(() => q.noteCompleted(-1)).toThrow(RangeError)
  })

  it('clear drops pending releases without touching the pool', () => {
    const pool = new PageColumnPool(1)
    const q = new DeferredReleases(pool)
    const a = pool.alloc()!
    q.noteSubmit()
    q.release([a])
    q.clear()
    expect(q.pendingCount).toBe(0)
    expect(pool.stateOf(a)).toBe('referenced')
  })

  it('closes the hazard: a second sequence cannot receive an in-flight column early', () => {
    const pool = new PageColumnPool(2)
    const q = new DeferredReleases(pool)
    const a = new SequencePageTable(pool, PAGE)
    const b = new SequencePageTable(pool, PAGE)

    // Sequence A fills the pool. Two submits are in flight — the second still
    // reads A's columns (generatePipelined's PIPELINE_DEPTH = 2) — when A's
    // pages are handed back.
    a.ensurePages(2)
    q.noteSubmit() // 1
    q.noteSubmit() // 2
    q.release(a.columnsSnapshot()) // after=2

    // Sequence B must NOT be handed those columns yet.
    expect(() => b.ensurePages(1)).toThrow(/pool exhausted/)
    expect(b.pageCount).toBe(0)

    // Completion of submit 1 proves nothing about submit 2: columns stay held
    // and B still cannot have them.
    expect(q.noteCompleted(1)).toBe(0)
    expect(() => b.ensurePages(1)).toThrow(/pool exhausted/)
    expect(b.pageCount).toBe(0)

    // Once completion through submit 2 is observed, the columns are safe.
    expect(q.noteCompleted(2)).toBe(2)
    expect(b.ensurePages(1)).toEqual([{ page: 0, column: 1 }]) // LIFO free stack: 1 was released last
    expect(pool.counts()).toEqual({ free: 1, cold: 0, referenced: 1 })
  })
})

describe('SequencePageTable.attachPrefix + dropMappings (PAGING_PLAN §3.4)', () => {
  /** Simulate captureEntry: the entry takes one extra pooled live reference on
   *  every mapped column, then this sequence's references are dropped. */
  const freeze = (pool: PageColumnPool, seq: SequencePageTable): number[] => {
    const cols = seq.columnsSnapshot()
    for (const c of cols) {
      pool.markPooled(c)
      pool.retain(c)
    }
    for (const c of seq.dropMappings()) pool.release(c)
    return cols
  }

  it('shares full pages by reference and allocates a private COW tail', () => {
    const pool = new PageColumnPool(8)
    const e = new SequencePageTable(pool, PAGE)
    e.ensurePages(4) // 3 full pages + 1 partial tail
    const cols = freeze(pool, e)
    expect(cols).toEqual([0, 1, 2, 3])
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 4 })
    expect(pool.liveRefCount(3)).toBe(1)
    expect(pool.isPooled(3)).toBe(true)

    const d = new SequencePageTable(pool, PAGE)
    const added = d.attachPrefix([0, 1, 2], 3)
    expect(added).toEqual([
      { page: 0, column: 0 },
      { page: 1, column: 1 },
      { page: 2, column: 2 },
      { page: 3, column: 4 },
    ])
    expect(d.columnsSnapshot()).toEqual([0, 1, 2, 4])
    // Shared full pages hold two references: the entry and the attaching sequence.
    expect(pool.liveRefCount(0)).toBe(2)
    expect(pool.liveRefCount(1)).toBe(2)
    expect(pool.liveRefCount(2)).toBe(2)
    // The entry's tail column is untouched and referenced only by the entry.
    expect(pool.liveRefCount(3)).toBe(1)
    expect(pool.isPooled(3)).toBe(true)
    // The COW destination is a fresh, sequence-owned column.
    expect(pool.liveRefCount(4)).toBe(1)
    expect(pool.isPooled(4)).toBe(false)
    expect(pool.stateOf(4)).toBe('referenced')
    expect(pool.counts()).toEqual({ free: 3, cold: 0, referenced: 5 })

    // Dropping the sequence's references returns shared pages to the entry
    // and frees the private tail.
    for (const c of d.dropMappings()) pool.release(c)
    expect(d.pageCount).toBe(0)
    expect(pool.liveRefCount(0)).toBe(1)
    expect(pool.liveRefCount(3)).toBe(1)
    expect(pool.stateOf(4)).toBe('free')
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 4 })
  })

  it('shares every page by reference and allocates nothing for a page-aligned entry', () => {
    const pool = new PageColumnPool(6)
    const e = new SequencePageTable(pool, PAGE)
    e.ensurePages(2)
    const cols = freeze(pool, e)
    const d = new SequencePageTable(pool, PAGE)
    expect(d.attachPrefix(cols, null)).toEqual([
      { page: 0, column: 0 },
      { page: 1, column: 1 },
    ])
    expect(pool.liveRefCount(0)).toBe(2)
    expect(pool.liveRefCount(1)).toBe(2)
    expect(pool.counts()).toEqual({ free: 4, cold: 0, referenced: 2 })
  })

  it('refuses a non-empty table, bad/duplicate/free columns and free tail sources without touching refs', () => {
    const pool = new PageColumnPool(6)
    const e = new SequencePageTable(pool, PAGE)
    e.ensurePages(3)
    freeze(pool, e) // entry owns [0,1,2]; 3,4,5 free

    const busy = new SequencePageTable(pool, PAGE)
    busy.ensurePages(1) // takes column 3
    expect(() => busy.attachPrefix([0], null)).toThrow(/empty table/)
    expect(pool.liveRefCount(0)).toBe(1)

    const d = new SequencePageTable(pool, PAGE)
    expect(() => d.attachPrefix([0, 0], null)).toThrow(/more than once/)
    expect(() => d.attachPrefix([0, 6], null)).toThrow(RangeError)
    expect(() => d.attachPrefix([0, 1.5], null)).toThrow(RangeError)
    expect(() => d.attachPrefix([4], null)).toThrow(/free/)
    expect(() => d.attachPrefix([0], 0)).toThrow(/also a shared full page/)
    expect(() => d.attachPrefix([0], 5)).toThrow(/free/)
    expect(() => d.attachPrefix([0], 7)).toThrow(RangeError)
    expect(d.pageCount).toBe(0)
    expect(pool.liveRefCount(0)).toBe(1)
    expect(pool.liveRefCount(1)).toBe(1)
    expect(pool.isPooled(4)).toBe(false)
  })

  it('rolls back retained references when the COW tail allocation exhausts the pool', () => {
    const pool = new PageColumnPool(2)
    const e = new SequencePageTable(pool, PAGE)
    e.ensurePages(2) // cols 0,1 — pool now full
    freeze(pool, e)  // entry owns both, one reference each

    const d = new SequencePageTable(pool, PAGE)
    // Sharing page 0 retains it, then the tail alloc finds nothing free/cold.
    expect(() => d.attachPrefix([0], 1)).toThrow(/pool exhausted/)
    expect(d.pageCount).toBe(0)
    expect(pool.liveRefCount(0)).toBe(1) // retained reference rolled back
    expect(pool.liveRefCount(1)).toBe(1) // tail source untouched
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 2 })
  })

  it('dropMappings empties the table and later allocations use fresh columns', () => {
    const pool = new PageColumnPool(4)
    const t = new SequencePageTable(pool, PAGE)
    t.ensurePages(2)
    expect(t.dropMappings()).toEqual([0, 1])
    expect(t.pageCount).toBe(0)
    expect(() => t.columnOf(0)).toThrow(/not mapped/)
    // Dropped columns are still referenced until released; new pages take the
    // next free columns.
    expect(t.ensurePages(2)).toEqual([
      { page: 0, column: 2 },
      { page: 1, column: 3 },
    ])
  })
})
