/**
 * SEQUENCE PAGE TABLE — one resident sequence's logical-page → physical-column
 * mapping (docs/PAGING_PLAN.md §3.3), plus the deferred-release gate later
 * phases must route column frees through.
 *
 * PURE TYPESCRIPT — no GPUDevice, no DOM. The engine owns one table per
 * sequence. The GPU `pageValues` buffer mirrors `columns` for logical pages
 * 0..pageCount-1; the engine writes one 4-byte entry when a page is FIRST
 * touched (never a whole-table rewrite), queue-ordered before the submit that
 * first reads or writes through that page.
 *
 * WHY LAZY ALLOCATION
 * -------------------
 * The identity fill this replaces assumed logical page p lives in physical
 * column p for the engine's whole life. That holds only while one sequence
 * owns the pool from page 0 upward; §3.4's attach maps a new sequence to a
 * shared prefix's columns, and §3.5's eviction frees columns in arbitrary
 * order. So a sequence's table is built as pages are allocated: `columns[0..]`
 * is the ordered list handed out by the pool, and every entry the sequence
 * needs exists before the step that touches it is submitted.
 *
 * Replays re-touch already-mapped pages (debugCompareReuse's fresh pass, a
 * hybrid rewind, an imported snapshot): `ensure*` is idempotent and returns an
 * empty list, so the nnz-pages count in `writeStepState` is checked against
 * the mapped table (`nnzPages <= pageCount`) rather than assumed equal to it.
 * Equality holds only while a first forward pass grows the mapping.
 *
 * ORDERING (the one invariant the engine must keep)
 * -------------------------------------------------
 * A page-table `writeBuffer` is only safe because it is issued BEFORE the
 * submit that first touches the page. `generatePipelined` keeps
 * PIPELINE_DEPTH = 2 steps in flight; see `DeferredReleases` for why a column
 * free cannot reuse the same queue-ordered shortcut.
 */

import { PageColumnPool } from './page-column-pool.js'

export interface PageAssignment {
  /** Logical page index (token position / pageSize). */
  page: number
  /** Physical page-column in every attention layer's KV buffer. */
  column: number
}

const NONE: readonly PageAssignment[] = Object.freeze([])

/**
 * A frozen resident KV prefix (docs/PAGING_PLAN.md §3.4): the token ids it
 * encodes and one physical page-column per logical page, in logical order
 * (ceil(ids.length / pageSize) columns). While the entry is alive the pool
 * holds one live reference on every column on the entry's behalf and marks
 * them `pooled`, so dropping a sequence's reference hands the column back to
 * the entry (referenced) instead of to `free`.
 */
export interface ResidentEntry {
  readonly ids: readonly number[]
  readonly columns: readonly number[]
}

export class SequencePageTable {
  readonly pageSize: number
  private readonly pool: PageColumnPool
  /** columns[page] = physical page-column mapped to that logical page. */
  private readonly columns: number[] = []

  constructor(pool: PageColumnPool, pageSize: number) {
    if (!Number.isInteger(pageSize) || pageSize < 1) {
      throw new Error(`SequencePageTable: pageSize must be a positive integer, got ${pageSize}`)
    }
    this.pool = pool
    this.pageSize = pageSize
  }

  /** Number of logical pages currently mapped (always a prefix 0..pageCount-1). */
  get pageCount(): number {
    return this.columns.length
  }

  /** Logical page covering token `position` (0-based). */
  pageOf(position: number): number {
    if (!Number.isInteger(position) || position < 0) {
      throw new RangeError(`SequencePageTable: position must be a non-negative integer, got ${position}`)
    }
    return Math.floor(position / this.pageSize)
  }

  /**
   * Ensure logical pages 0..count-1 are mapped, allocating only the missing
   * tail in increasing page order. Returns the entries created by THIS call
   * (empty when the mapped prefix already covers `count`).
   *
   * Atomic on failure: columns allocated earlier inside a request that then
   * runs out of pool are released and the table is left unchanged — a failed
   * ensure must not leak referenced columns the caller never got a mapping
   * for.
   */
  ensurePages(count: number): readonly PageAssignment[] {
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError(`SequencePageTable: page count must be a non-negative integer, got ${count}`)
    }
    if (count <= this.columns.length) return NONE
    if (count > this.pool.capacity) {
      throw new RangeError(
        `SequencePageTable: requested ${count} pages, pool capacity is ${this.pool.capacity}`,
      )
    }
    const before = this.columns.length
    const added: PageAssignment[] = []
    for (let page = before; page < count; page++) {
      const column = this.pool.alloc()
      if (column === null) {
        for (let i = before; i < this.columns.length; i++) this.pool.release(this.columns[i])
        this.columns.length = before
        throw new Error(
          `SequencePageTable: pool exhausted at logical page ${page} ` +
          `(capacity ${this.pool.capacity}, ${JSON.stringify(this.pool.counts())})`,
        )
      }
      this.columns.push(column)
      added.push({ page, column })
    }
    return added
  }

  /** Ensure the logical page holding token `position` is mapped. */
  ensurePosition(position: number): readonly PageAssignment[] {
    return this.ensurePages(this.pageOf(position) + 1)
  }

  /** Ensure every logical page touched by the token range [start, start+len). */
  ensureTokenRange(start: number, len: number): readonly PageAssignment[] {
    if (!Number.isInteger(start) || start < 0) {
      throw new RangeError(`SequencePageTable: range start must be a non-negative integer, got ${start}`)
    }
    if (!Number.isInteger(len) || len < 0) {
      throw new RangeError(`SequencePageTable: range length must be a non-negative integer, got ${len}`)
    }
    if (len === 0) return NONE
    return this.ensurePages(this.pageOf(start + len - 1) + 1)
  }

  /** Physical column mapped to a mapped logical page. */
  columnOf(page: number): number {
    if (!Number.isInteger(page) || page < 0 || page >= this.columns.length) {
      throw new RangeError(
        `SequencePageTable: logical page ${page} is not mapped (${this.columns.length} mapped)`,
      )
    }
    return this.columns[page]
  }

  /** Copy of the mapped columns in logical-page order. */
  columnsSnapshot(): number[] {
    return this.columns.slice()
  }

  /**
   * TEST SEAM (engine.setPageTable): replace the mapping with an arbitrary
   * permutation of ALL pool columns, taking one live reference on each.
   * Valid only on an unmapped table whose pool is untouched — the seam exists
   * to prove readers and writers honour the table, not as a runtime path.
   */
  adoptPermutation(pageVals: ArrayLike<number>): void {
    const cap = this.pool.capacity
    if (pageVals.length !== cap) {
      throw new Error(`adoptPermutation: expected ${cap} entries, got ${pageVals.length}`)
    }
    if (this.columns.length !== 0) {
      throw new Error('adoptPermutation: the sequence already mapped pages — call it before the first forward pass')
    }
    const counts = this.pool.counts()
    if (counts.free !== cap || counts.cold !== 0 || counts.referenced !== 0) {
      throw new Error(`adoptPermutation: expected an untouched pool, found ${JSON.stringify(counts)}`)
    }
    const seen = new Uint8Array(cap)
    for (let i = 0; i < cap; i++) {
      const v = pageVals[i]
      if (!Number.isInteger(v) || v < 0 || v >= cap) {
        throw new RangeError(`adoptPermutation: entry ${i} is ${v}, outside the ${cap}-column pool`)
      }
      if (seen[v]) throw new Error(`adoptPermutation: column ${v} appears more than once`)
      seen[v] = 1
    }
    // Every column gets one live reference held by this sequence. `alloc`
    // returns each column once, and pageVals is a permutation of the same
    // set, so the pool's referenced set matches the mapping exactly.
    for (let p = 0; p < cap; p++) {
      if (this.pool.alloc() === null) {
        throw new Error(`adoptPermutation: pool exhaustion at ${p}/${cap}`)
      }
      this.columns.push(pageVals[p])
    }
  }

  /**
   * ATTACH (§3.4): map a resident entry's FULL logical pages to its existing
   * columns instead of allocating new ones. The table must be empty.
   *
   * `fullColumns` become logical pages 0..n-1; each takes one additional live
   * reference (`pool.retain`) and is mapped at the same index. With
   * `tailSource !== null` one fresh column is allocated for the entry's
   * partial tail page `n` — the CALLER copies the tail bytes from `tailSource`
   * into it before the next forward — and mapped there. `tailSource` is
   * validated but NOT referenced: the entry keeps its own tail column
   * untouched, which is the copy-on-write half of §3.4. Pass `null` for a
   * page-aligned entry (no tail page, no copy).
   *
   * Atomic: refuses without mutating the table or leaking references when the
   * table is not empty, a column is out of range / free / duplicated, or the
   * tail allocation finds no free or cold column. Returns every assignment
   * this call created (shared full pages in order, the fresh tail last).
   */
  attachPrefix(fullColumns: readonly number[], tailSource: number | null): readonly PageAssignment[] {
    if (this.columns.length !== 0) {
      throw new Error(
        `attachPrefix: the sequence already maps ${this.columns.length} page(s) — attach on an empty table`,
      )
    }
    for (let i = 0; i < fullColumns.length; i++) {
      const c = fullColumns[i]
      if (!Number.isInteger(c) || c < 0 || c >= this.pool.capacity) {
        throw new RangeError(`attachPrefix: column ${c} outside 0..${this.pool.capacity - 1}`)
      }
      if (fullColumns.indexOf(c, i + 1) !== -1) {
        throw new Error(`attachPrefix: column ${c} appears more than once`)
      }
      if (this.pool.stateOf(c) === 'free') {
        throw new Error(`attachPrefix: column ${c} is free — nothing owns it to share`)
      }
    }
    if (tailSource !== null) {
      if (!Number.isInteger(tailSource) || tailSource < 0 || tailSource >= this.pool.capacity) {
        throw new RangeError(`attachPrefix: tail source column ${tailSource} outside 0..${this.pool.capacity - 1}`)
      }
      if (fullColumns.includes(tailSource)) {
        throw new Error(`attachPrefix: tail source column ${tailSource} is also a shared full page`)
      }
      if (this.pool.stateOf(tailSource) === 'free') {
        throw new Error(`attachPrefix: tail source column ${tailSource} is free — cannot copy from an unowned column`)
      }
    }
    // Validation done: retain the shared pages, then allocate the COW tail.
    // Exhaustion undoes the retains so a failed attach leaves no references.
    for (const c of fullColumns) this.pool.retain(c)
    let tailColumn: number | null = null
    if (tailSource !== null) {
      tailColumn = this.pool.alloc()
      if (tailColumn === null) {
        for (const c of fullColumns) this.pool.release(c)
        throw new Error(
          `attachPrefix: pool exhausted allocating the tail copy ` +
          `(capacity ${this.pool.capacity}, ${JSON.stringify(this.pool.counts())})`,
        )
      }
    }
    const added: PageAssignment[] = []
    for (let p = 0; p < fullColumns.length; p++) {
      this.columns.push(fullColumns[p])
      added.push({ page: p, column: fullColumns[p] })
    }
    if (tailColumn !== null) {
      added.push({ page: this.columns.length, column: tailColumn })
      this.columns.push(tailColumn)
    }
    return added
  }

  /**
   * Drop every logical-page mapping and return the columns in logical-page
   * order. The sequence's live reference on each is NOT released here: the
   * caller drops it — synchronously only when another owner (a captured
   * entry) keeps the column alive, otherwise through DeferredReleases once
   * GPU work that may still read it has completed (§3.3/§3.4).
   */
  dropMappings(): number[] {
    return this.columns.splice(0, this.columns.length)
  }
}

/**
 * DEFERRED COLUMN RELEASES — PAGING_PLAN §3.3's ordering rule.
 *
 * Releasing a column and immediately reallocating it is NOT safe while GPU
 * work that may still read it is in flight: `generatePipelined` keeps
 * PIPELINE_DEPTH = 2 steps queued and its finally drains readbacks, not GPU
 * work. The queue-ordered `writeBuffer` trick that makes a table entry safe
 * before its submit does not help a free: the next sequence's writes would be
 * queued AFTER the previous sequence's in-flight reads.
 *
 * A release is tagged with the number of submits issued when it was requested
 * (`after`). Every GPU operation that can reference the column belongs to one
 * of submits 1..after, so once completion of submit `after` (or any later
 * one — the queue is FIFO) is observed, the column is safe to hand back. Until
 * then it stays pending: never reallocated, never lost.
 *
 * Phase 3.3 has no release path (one sequence, no attach or eviction).
 * Phase 3.4/3.5 must route every column free through this queue and report
 * submissions/completions with noteSubmit()/noteCompleted().
 */
export class DeferredReleases {
  private readonly pool: PageColumnPool
  private readonly pending: Array<{ columns: number[]; after: number }> = []
  private issued = 0
  private confirmed = 0

  constructor(pool: PageColumnPool) {
    this.pool = pool
  }

  /** Submits issued so far. */
  get issuedSubmits(): number { return this.issued }
  /** Highest submit ordinal whose GPU completion has been confirmed. */
  get confirmedSubmit(): number { return this.confirmed }
  /** Columns waiting for a completion (safe to report as resident, not free). */
  get pendingCount(): number {
    let n = 0
    for (const p of this.pending) n += p.columns.length
    return n
  }

  /** Record one more submit of work that may reference this table's columns.
   *  Returns its 1-based ordinal. */
  noteSubmit(): number {
    this.issued += 1
    return this.issued
  }

  /** Tag columns for release. With no submit issued yet they return to the
   *  pool immediately; otherwise they wait until completeness of the submits
   *  issued so far is observed. */
  release(columns: readonly number[]): void {
    if (columns.length === 0) return
    for (const c of columns) {
      if (!Number.isInteger(c) || c < 0 || c >= this.pool.capacity) {
        throw new RangeError(`DeferredReleases.release: column ${c} outside 0..${this.pool.capacity - 1}`)
      }
    }
    if (this.issued === 0) {
      for (const c of columns) this.pool.release(c)
      return
    }
    this.pending.push({ columns: [...columns], after: this.issued })
  }

  /**
   * Confirm GPU completion of every submit through ordinal `through` (1..issued;
   * default: all submits issued so far). Call after an awaited
   * `queue.onSubmittedWorkDone()`, or with the ordinal of the submit whose
   * readback copy just resolved. Returns the number of columns returned to
   * the pool.
   */
  noteCompleted(through: number = this.issued): number {
    if (!Number.isInteger(through) || through < 0 || through > this.issued) {
      throw new RangeError(`DeferredReleases.noteCompleted: ${through} outside 0..${this.issued}`)
    }
    if (through > this.confirmed) this.confirmed = through
    let freed = 0
    for (let i = 0; i < this.pending.length; ) {
      const p = this.pending[i]
      if (this.confirmed >= p.after) {
        for (const c of p.columns) this.pool.release(c)
        freed += p.columns.length
        this.pending.splice(i, 1)
      } else {
        i++
      }
    }
    return freed
  }

  /** Drop pending releases without touching the pool (engine teardown). */
  clear(): void {
    this.pending.length = 0
  }
}
