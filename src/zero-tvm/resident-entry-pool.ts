/**
 * RESIDENT ENTRY POOL — multi-entry resident KV registry with tail-first,
 * cost-aware eviction over one PageColumnPool (docs/PAGING_PLAN.md §3.5).
 *
 * PURE TYPESCRIPT — no GPUDevice, no DOM.
 *
 * WHAT AN ENTRY IS
 * ----------------
 * A ResidentEntry (§3.4) is a frozen prefix: token ids plus one page-column
 * per logical page, each column held by the entry's own live reference and
 * marked `pooled` in PageColumnPool. This registry tracks those entries,
 * assigns each a last-attach tick (`touch` on insert/attach), and — only when
 * the pool cannot satisfy an allocation from free or cold columns — reclaims
 * columns by TRUNCATING entries from the TAIL, one logical page at a time.
 * Every surviving entry is still a valid prefix: after dropping tail pages
 * `ids` is cut to `keptPages * pageSize` and `columns` is its original leading
 * slice. Nothing is ever removed from the middle of an entry: no holes.
 *
 * Ownership contract: `register` accepts only ENTRY-OWNED columns — pooled,
 * state `referenced`, at least one live reference (§3.4 captureEntry's
 * shape). An unpooled column belongs to a live sequence; pooling it would make
 * the sequence's later release drop the column to COLD while the entry still
 * names it, so registration refuses it rather than trusting the caller.
 *
 * WHY NOT PLAIN LRU (the plan's own counterexample)
 * -------------------------------------------------
 * The pool is a prefix pool: entries cannot be relocated or partially reused,
 * and every lost page costs a re-prefill. Plain last-attach LRU evicts the
 * least-recently-touched entry — so a small system-prompt entry touched every
 * turn pushes out a large, expensive conversation prefix that merely happened
 * not to be touched this minute. Victim order is therefore cost-aware:
 *
 *   1. fewest reclaimable tail pages (`pages - floorPages`, ascending) first —
 *      entries with the least to lose and the cheapest recompute go first;
 *   2. ties broken by last-attach LRU (lowest `lastUsed`), then id;
 *   3. inside the victim, strictly TAIL-FIRST, one page per step.
 *
 * `floorPages` (default RESIDENT_ENTRY_FLOOR_PAGES = 4) is the floor: an entry
 * at or below it is never truncated. `reclaim(needed)` frees at most `needed`
 * columns and may return 0 or fewer — callers turn that into
 * `alloc() === null`, never a throw.
 *
 * HARD INVARIANTS (pinned by tests/unit/resident-entry-pool.test.ts)
 * ------------------------------------------------------------------
 * - A column with an external live reference (`liveRefCount > 1`, e.g. a
 *   sequence attached through the entry) is never released by eviction: the
 *   truncation stops rather than skip the page (that would punch a hole).
 * - A pinned column is never reclaimed.
 * - Freeing a column is `pool.release(entryRef)` (1 -> 0, pooled -> COLD) then
 *   `pool.evict(col)` (COLD unpinned -> FREE), so nothing an active sequence
 *   can read is ever handed out.
 *
 * ALLOCATOR WIRING: the constructor installs `pool.setReclaimer(() =>
 * this.reclaim(1))`, so a PageColumnPool that runs out of free and cold
 * columns asks the registry for one column before returning null. One registry
 * per pool: installing a second while the first is still attached throws, and
 * `dispose()` removes this registry's hook (idempotent).
 *
 * FREE ORDERING: by default eviction frees tail columns synchronously
 * (release -> cold -> evict), which is safe only for pure registries with no
 * GPU readers. An engine passes `release`: dropped columns are first UNMARKED
 * pooled (ownership dropped, so a stale entry naming them can never be
 * re-registered during the wait) and handed to that sink instead (the engine
 * uses DeferredReleases and confirms after GPU completion, like
 * SequencePageTable.detach §3.3/§3.4), keeping the pool reference until then
 * so a pipelined submit can never read a reallocated column.
 */

import type { PageColumnPool } from './page-column-pool.js'
import type { ResidentEntry } from './sequence-page-table.js'

/** "A few pages": the truncation floor of §3.5. */
export const RESIDENT_ENTRY_FLOOR_PAGES = 4

export interface ResidentEntryRecord {
  readonly id: string
  /** Token ids; a prefix of the registered ids, page-aligned once truncated. */
  readonly ids: readonly number[]
  /** Entry-owned physical page-columns in logical-page order. */
  readonly columns: readonly number[]
  /** Tick of insertion or the last `touch` (monotonic, 1-based). */
  readonly lastUsed: number
  /** Tick at insertion. */
  readonly insertedAt: number
}

export interface ResidentEntryPoolOptions {
  pool: PageColumnPool
  pageSize: number
  /** Truncation floor in pages (§3.5 "never evict below a few pages"). */
  floorPages?: number
  /**
   * Engine wiring hook (§3.6): when supplied, dropping a tail column hands it
   * to this sink INSTEAD of releasing/evicting it synchronously. The caller
   * must release the column back to the pool exactly once when GPU work that
   * may still read it has completed (the engine routes it through
   * DeferredReleases). Until then the column keeps its pool reference, so
   * alloc() cannot hand it out.
   */
  release?: (columns: readonly number[]) => void
}

interface EntryState {
  id: string
  ids: number[]
  columns: number[]
  lastUsed: number
  insertedAt: number
}

export class ResidentEntryPool {
  readonly pool: PageColumnPool
  readonly pageSize: number
  readonly floorPages: number
  private readonly entriesById = new Map<string, EntryState>()
  private readonly ownerByColumn = new Map<number, string>()
  private readonly releaseSink: ((columns: readonly number[]) => void) | null
  private tick = 0
  private readonly reclaimOne = (): number => this.reclaim(1)

  constructor(opts: ResidentEntryPoolOptions) {
    if (!Number.isInteger(opts.pageSize) || opts.pageSize < 1) {
      throw new Error(`ResidentEntryPool: pageSize must be a positive integer, got ${opts.pageSize}`)
    }
    const floorPages = opts.floorPages ?? RESIDENT_ENTRY_FLOOR_PAGES
    if (!Number.isInteger(floorPages) || floorPages < 1) {
      throw new Error(`ResidentEntryPool: floorPages must be a positive integer, got ${floorPages}`)
    }
    this.pool = opts.pool
    this.pageSize = opts.pageSize
    this.floorPages = floorPages
    this.releaseSink = opts.release ?? null
    // Exhaustion hook: alloc() asks reclaim(1) only after free and cold are
    // both empty, then retries once if a column was freed. setReclaimer
    // throws if another registry (or hook) already owns the pool's slot.
    this.pool.setReclaimer(this.reclaimOne)
  }

  /**
   * Detach this registry's reclaimer from the pool (teardown; idempotent).
   * The registry stays usable for register/touch/truncate/reclaim; only
   * automatic eviction on alloc() exhaustion stops.
   */
  dispose(): void {
    this.pool.clearReclaimer(this.reclaimOne)
  }

  get size(): number {
    return this.entriesById.size
  }

  /** Registered entry ids, insertion order. */
  ids(): string[] {
    return [...this.entriesById.keys()]
  }

  private require(id: string): EntryState {
    const s = this.entriesById.get(id)
    if (!s) throw new Error(`ResidentEntryPool: unknown entry "${id}"`)
    return s
  }

  private snapshot(s: EntryState): ResidentEntryRecord {
    return { id: s.id, ids: [...s.ids], columns: [...s.columns], lastUsed: s.lastUsed, insertedAt: s.insertedAt }
  }

  /** Current record for an entry (a copy — mutate through the pool API). */
  get(id: string): ResidentEntryRecord | undefined {
    const s = this.entriesById.get(id)
    return s ? this.snapshot(s) : undefined
  }

  /**
   * Register a resident entry and ADOPT its existing live reference per
   * column (§3.4 captureEntry's entry-owned columns: pooled, state
   * `referenced`, one live reference). Rejects malformed entries, free/cold
   * columns, UNPOOLED columns (a live sequence's own column would go COLD on
   * its release while the entry still names it), duplicates within the entry,
   * columns already owned by another registered entry, and pools whose
   * reclaimer slot is already taken by another registry.
   */
  register(id: string, entry: ResidentEntry): ResidentEntryRecord {
    if (typeof id !== 'string' || id.length === 0) {
      throw new Error('ResidentEntryPool.register: id must be a non-empty string')
    }
    if (this.entriesById.has(id)) {
      throw new Error(`ResidentEntryPool.register: entry "${id}" is already registered`)
    }
    const ids = Array.from(entry.ids)
    if (ids.length === 0) throw new Error(`ResidentEntryPool.register(${id}): ids must be non-empty`)
    for (const t of ids) {
      if (!Number.isInteger(t) || t < 0) {
        throw new RangeError(`ResidentEntryPool.register(${id}): token id ${t} is not a non-negative integer`)
      }
    }
    const pages = Math.ceil(ids.length / this.pageSize)
    const columns = Array.from(entry.columns)
    if (columns.length !== pages) {
      throw new Error(
        `ResidentEntryPool.register(${id}): ${ids.length} tokens need ${pages} page-column(s), got ${columns.length}`,
      )
    }
    const seen = new Set<number>()
    for (const c of columns) {
      if (!Number.isInteger(c) || c < 0 || c >= this.pool.capacity) {
        throw new RangeError(`ResidentEntryPool.register(${id}): column ${c} outside 0..${this.pool.capacity - 1}`)
      }
      if (seen.has(c)) {
        throw new Error(`ResidentEntryPool.register(${id}): column ${c} appears more than once`)
      }
      seen.add(c)
      const other = this.ownerByColumn.get(c)
      if (other !== undefined) {
        throw new Error(`ResidentEntryPool.register(${id}): column ${c} is already owned by entry "${other}"`)
      }
      if (this.pool.stateOf(c) !== 'referenced' || this.pool.liveRefCount(c) < 1) {
        throw new Error(
          `ResidentEntryPool.register(${id}): column ${c} is ${this.pool.stateOf(c)} — the entry must hold a live reference`,
        )
      }
      if (!this.pool.isPooled(c)) {
        throw new Error(
          `ResidentEntryPool.register(${id}): column ${c} is not pooled — only entry-owned columns (captureEntry) ` +
          'may be registered; an unpooled sequence column would be released to FREE while the entry still names it',
        )
      }
    }
    const now = ++this.tick
    const state: EntryState = { id, ids, columns, lastUsed: now, insertedAt: now }
    this.entriesById.set(id, state)
    for (const c of columns) this.ownerByColumn.set(c, id)
    return this.snapshot(state)
  }

  /** Mark an entry as just attached/used (last-attach LRU tick). */
  touch(id: string): number {
    const s = this.require(id)
    s.lastUsed = ++this.tick
    return s.lastUsed
  }

  /**
   * Explicitly truncate an entry to its first `keepPages` logical pages.
   * Refuses below the floor; drops tail pages only while the tail column is
   * free of external references and unpinned (otherwise stops and returns how
   * many pages it dropped). With a sink the dropped columns are unmarked
   * pooled and handed to it (released later, after GPU completion); without
   * one they are freed to the pool immediately. Keeps `ids` a page-aligned
   * prefix of the original tokens.
   */
  truncate(id: string, keepPages: number): number {
    const s = this.require(id)
    if (!Number.isInteger(keepPages) || keepPages < 0) {
      throw new RangeError(`ResidentEntryPool.truncate: keepPages must be a non-negative integer, got ${keepPages}`)
    }
    if (keepPages > s.columns.length) {
      throw new RangeError(
        `ResidentEntryPool.truncate(${id}): keepPages ${keepPages} exceeds the ${s.columns.length} mapped page(s)`,
      )
    }
    if (keepPages < this.floorPages) {
      throw new Error(
        `ResidentEntryPool.truncate(${id}): keepPages ${keepPages} is below the ${this.floorPages}-page floor`,
      )
    }
    return this.dropTo(s, keepPages)
  }

  /**
   * Evict up to `needed` columns, tail-first, victim by cost-aware LRU order
   * (fewest reclaimable pages; last-attach LRU tie-break; id tie-break).
   * Returns the number of columns actually dropped from entries — 0 when
   * every entry is at the floor, pinned, or held by a live sequence. With a
   * `release` sink the dropped columns are unmarked pooled and handed to it
   * (released later, after GPU completion); without one they are freed to the
   * pool immediately. Never throws on shortage.
   */
  reclaim(needed: number): number {
    if (!Number.isInteger(needed) || needed < 0) {
      throw new RangeError(`ResidentEntryPool.reclaim: needed must be a non-negative integer, got ${needed}`)
    }
    let freed = 0
    while (freed < needed) {
      const victim = this.pickVictim()
      if (!victim) break
      const got = this.dropTo(victim, victim.columns.length - 1)
      if (got === 0) break // defensive: pickVictim verified the tail is evictable
      freed += got
    }
    return freed
  }

  /** Cost-aware victim: fewest reclaimable tail pages first, then last-attach
   *  LRU, then id. Only entries above the floor with an evictable tail. */
  private pickVictim(): EntryState | null {
    let best: EntryState | null = null
    let bestReclaimable = 0
    for (const s of this.entriesById.values()) {
      const reclaimable = s.columns.length - this.floorPages
      if (reclaimable <= 0) continue
      const tail = s.columns[s.columns.length - 1]
      if (this.pool.liveRefCount(tail) !== 1 || this.pool.isPinned(tail)) continue
      if (
        best === null ||
        reclaimable < bestReclaimable ||
        (reclaimable === bestReclaimable &&
          (s.lastUsed < best.lastUsed || (s.lastUsed === best.lastUsed && s.id < best.id)))
      ) {
        best = s
        bestReclaimable = reclaimable
      }
    }
    return best
  }

  /** Drop tail pages until `s.columns.length === keepPages`, one page per
   *  step, never skipping a page (no holes). Stops early if the tail column
   *  has an external reference or is pinned. */
  private dropTo(s: EntryState, keepPages: number): number {
    let freed = 0
    while (s.columns.length > keepPages) {
      const col = s.columns[s.columns.length - 1]
      // External reference (attached live sequence) or pinned: the tail cannot
      // be freed, and dropping anything under it would punch a hole.
      if (this.pool.liveRefCount(col) !== 1 || this.pool.isPinned(col)) break
      if (this.releaseSink) {
        // Engine wiring: drop ownership first (pooled -> unpooled) so a stale
        // entry naming this column cannot be re-registered while the release
        // is pending; the column keeps its live reference until the sink
        // releases it after GPU completion (DeferredReleases), so alloc()
        // cannot reuse it while pipelined work may still read it.
        this.pool.unmarkPooled(col)
        this.releaseSink([col])
      } else {
        this.pool.release(col) // 1 -> 0, pooled -> COLD
        if (!this.pool.evict(col)) { // defensive: restore the entry reference
          this.pool.retain(col)
          break
        }
      }
      s.columns.pop()
      this.ownerByColumn.delete(col)
      freed++
    }
    if (freed > 0) {
      // A retained prefix must claim page-aligned token coverage.
      s.ids = s.ids.slice(0, s.columns.length * this.pageSize)
    }
    return freed
  }
}
