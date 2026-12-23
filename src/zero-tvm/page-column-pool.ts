/**
 * PAGE-COLUMN POOL — resident KV allocator state (docs/PAGING_PLAN.md §3.2).
 *
 * The unit of allocation is a PAGE-COLUMN: a physical slot `p` that names slab
 * `p` in EVERY attention layer's KV buffer at once. That is what lets one
 * `pageValues` buffer of `poolPages` i32 serve every layer without adding a
 * binding or rebuilding bind groups. It gives up per-layer eviction, which
 * nobody wants anyway: a prefix's page must leave every layer together.
 *
 * PURE TYPESCRIPT — no GPUDevice, no DOM. `SequencePageTable` (sequence-page-
 * table.ts, §3.3) maps one sequence's logical pages onto these columns;
 * §3.4's attach (tail-page COW) shares them by reference/retain;
 * `ResidentEntryPool` (resident-entry-pool.ts, §3.5) registers entries on one
 * pool and evicts tail pages through the optional reclaimer hook below.
 *
 * STATE AND THE BUG THIS SHAPE PREVENTS
 * -------------------------------------
 * `liveRefs` and `pooled` are deliberately TWO arrays. A column can be owned
 * by a pooled entry (`pooled=1`) and still be referenced by a live sequence
 * (`liveRefs>0`). Collapsing them into one counter makes release decrement the
 * ownership flag to zero, the allocator hands that column out while the entry
 * still names it, the entry's chain hash still validates on attach, and the
 * next turn reads a stranger's context as its own prefix — same origin, no
 * error. So:
 *
 *     referenced: liveRefs > 0            (may or may not be pooled)
 *     cold:       liveRefs == 0, pooled=1 (owned by an idle entry; reclaimable)
 *     free:       liveRefs == 0, pooled=0 (unowned; ready)
 *
 * `alloc()` returns a free column if one exists, else reclaims a COLD,
 * UNPINNED column, else asks the installed §3.5 reclaimer for one column and
 * retries once, else returns null. It never throws on exhaustion: it is
 * called while building a command encoder, and a pool that can wedge the
 * engine is worse than one that falls back. Pinned columns (protecting a hot
 * entry from eviction) are skipped by both alloc and evict.
 *
 * Column ids returned by `alloc()` carry ONE live reference. `retain` takes an
 * additional reference (e.g. a second sequence attaching to a shared block),
 * `release` drops one and throws on a double release. When the last reference
 * drops, a pooled column becomes cold; an unpooled column becomes free.
 */

export type PageColumnState = 'free' | 'cold' | 'referenced'

export interface PageColumnCounts {
  free: number
  cold: number
  referenced: number
}

export interface PageChainHash {
  hi: bigint
  lo: bigint
}

/** Order in which `alloc()` hands out freshly free columns: lowest index
 *  first (default) or highest first (the reverse-allocation gate). */
export type PageColumnOrder = 'ascending' | 'descending'

const FREE = 0
const COLD = 1
const REFERENCED = 2

export class PageColumnPool {
  readonly capacity: number
  readonly order: PageColumnOrder
  /** Stacks are LIFO for deterministic allocation; cold may hold stale entries
   *  left behind when a cold column is retained or evicted, skipped on pop. */
  private readonly freeStack: number[] = []
  private readonly coldStack: number[] = []
  private readonly liveRefs: Int32Array
  private readonly pooled: Uint8Array
  private readonly pinned: Uint8Array
  private readonly state: Uint8Array
  /** 128-bit chain hash cached per column (two u64 words), cleared when a
   *  column becomes free or is reallocated. Meaning is defined by attach/evict
   *  in Phase 3.4; the allocator only guarantees the lifecycle. */
  private readonly chainHash: BigUint64Array
  /** §3.5 eviction hook: called only when free and cold cannot supply a
   *  column; returns the number of columns it freed (0 = none). */
  private reclaimer: (() => number) | null = null
  /** Reentrancy guard: an alloc() made from inside the reclaimer gets null
   *  instead of recursing. */
  private inReclaimer = false

  constructor(capacity: number, order: PageColumnOrder = 'ascending') {
    if (!Number.isInteger(capacity) || capacity < 1) {
      throw new Error(`PageColumnPool: capacity must be a positive integer, got ${capacity}`)
    }
    if (order !== 'ascending' && order !== 'descending') {
      throw new Error(`PageColumnPool: order must be 'ascending' or 'descending', got ${String(order)}`)
    }
    this.capacity = capacity
    this.order = order
    this.liveRefs = new Int32Array(capacity)
    this.pooled = new Uint8Array(capacity)
    this.pinned = new Uint8Array(capacity)
    this.state = new Uint8Array(capacity) // all FREE
    this.chainHash = new BigUint64Array(capacity * 2)
    // The free stack is LIFO, so push in the INVERSE of the pop order:
    // ascending hands out 0,1,2…; descending hands out capacity-1, capacity-2,…
    // A descending pool forces a fresh sequence's logical pages into the HIGH
    // physical columns — the non-identity allocation gate of PAGING_PLAN §3.3.
    if (order === 'ascending') for (let c = capacity - 1; c >= 0; c--) this.freeStack.push(c)
    else for (let c = 0; c < capacity; c++) this.freeStack.push(c)
  }

  private check(col: number): void {
    if (!Number.isInteger(col) || col < 0 || col >= this.capacity) {
      throw new RangeError(`PageColumnPool: column ${col} outside 0..${this.capacity - 1}`)
    }
  }

  /**
   * Install (or clear) the §3.5 reclaimer: called ONLY when neither the free
   * stack nor the cold stack can supply a column. It must free columns
   * (releasing / evicting registered entry tails) and return how many it
   * freed; `alloc()` retries the free/cold scan once when that count is
   * positive and otherwise returns null. An `alloc()` made from inside the
   * reclaimer returns null (no recursion). At most ONE reclaimer exists per
   * pool: installing a different one while another is present throws —
   * ResidentEntryPool.dispose() clears its own.
   */
  setReclaimer(fn: (() => number) | null): void {
    if (fn !== null && this.reclaimer !== null && this.reclaimer !== fn) {
      throw new Error('PageColumnPool.setReclaimer: a reclaimer is already installed — clear it first (ResidentEntryPool.dispose())')
    }
    this.reclaimer = fn
  }

  /** Remove the reclaimer when `fn` is the installed one (or when no `fn` is
   *  given); a different installed reclaimer is left untouched. */
  clearReclaimer(fn?: () => number): void {
    if (this.reclaimer === null) return
    if (fn !== undefined && this.reclaimer !== fn) return
    this.reclaimer = null
  }

  /** Free first, then cold and unpinned; null when neither supplies one. */
  private takeAvailable(): number | null {
    while (this.freeStack.length > 0) {
      const c = this.freeStack.pop()!
      if (this.state[c] !== FREE) continue // defensive: never hand out a stale entry
      this.state[c] = REFERENCED
      this.liveRefs[c] = 1
      this.pooled[c] = 0
      this.pinned[c] = 0
      this.chainHash[c * 2] = 0n
      this.chainHash[c * 2 + 1] = 0n
      return c
    }
    for (let i = this.coldStack.length - 1; i >= 0; i--) {
      const c = this.coldStack[i]
      if (this.state[c] !== COLD) { this.coldStack.splice(i, 1); continue }
      if (this.pinned[c] || this.liveRefs[c] !== 0) continue
      this.coldStack.splice(i, 1)
      this.state[c] = REFERENCED
      this.liveRefs[c] = 1
      this.pooled[c] = 0
      this.pinned[c] = 0
      this.chainHash[c * 2] = 0n
      this.chainHash[c * 2 + 1] = 0n
      return c
    }
    return null
  }

  /** Allocate a column with one live reference. Free first, then cold and
   *  unpinned; when both are exhausted the §3.5 reclaimer (if installed) gets
   *  one chance to free entry tail columns; null when the pool is full of
   *  live/pinned columns. Never throws on exhaustion. */
  alloc(): number | null {
    const col = this.takeAvailable()
    if (col !== null) return col
    if (this.reclaimer && !this.inReclaimer) {
      let freed = 0
      this.inReclaimer = true
      try {
        freed = this.reclaimer()
      } finally {
        this.inReclaimer = false
      }
      if (freed > 0) return this.takeAvailable()
    }
    return null
  }

  /** Take an additional live reference on a non-free column. A cold column
   *  becomes referenced again; its pooled ownership and hash are unchanged. */
  retain(col: number): void {
    this.check(col)
    if (this.state[col] === FREE) throw new Error(`retain(${col}): column is free`)
    this.liveRefs[col] += 1
    this.state[col] = REFERENCED
  }

  /** Drop one live reference. Throws on a double release (no live reference).
   *  The last reference sends a pooled column to COLD and an unpooled one to
   *  FREE (clearing pin and hash). */
  release(col: number): void {
    this.check(col)
    if (this.liveRefs[col] <= 0) throw new Error(`release(${col}): double release (no live reference)`)
    this.liveRefs[col] -= 1
    if (this.liveRefs[col] > 0) return
    if (this.pooled[col]) {
      this.state[col] = COLD
      this.coldStack.push(col)
    } else {
      this.toFree(col)
    }
  }

  /** Mark a non-free column as owned by a pooled entry. Ownership persists
   *  while it is referenced and sends it to COLD when refs reach zero. */
  markPooled(col: number): void {
    this.check(col)
    if (this.state[col] === FREE) throw new Error(`markPooled(${col}): column is free`)
    this.pooled[col] = 1
  }

  /** Clear the pooled ownership flag on a non-free column — the owning entry
   *  dropped it (e.g. handed to an engine's deferred release sink). State,
   *  live references and pin are untouched; a later release sends the column
   *  to FREE (unpooled), not COLD, and `register()` refuses it until the
   *  column is captured into a new entry. */
  unmarkPooled(col: number): void {
    this.check(col)
    if (this.state[col] === FREE) throw new Error(`unmarkPooled(${col}): column is free`)
    this.pooled[col] = 0
  }

  /** Protect a non-free column from alloc-reclaim and evict. */
  pin(col: number): void {
    this.check(col)
    if (this.state[col] === FREE) throw new Error(`pin(${col}): column is free`)
    this.pinned[col] = 1
  }

  unpin(col: number): void {
    this.check(col)
    this.pinned[col] = 0
  }

  /** Free a COLD, unpinned column. Referenced, pinned or already-free columns
   *  are never freed; returns false in those cases. */
  evict(col: number): boolean {
    this.check(col)
    if (this.state[col] !== COLD) return false
    if (this.pinned[col]) return false
    this.toFree(col)
    return true
  }

  private toFree(col: number): void {
    this.state[col] = FREE
    this.liveRefs[col] = 0
    this.pooled[col] = 0
    this.pinned[col] = 0
    this.chainHash[col * 2] = 0n
    this.chainHash[col * 2 + 1] = 0n
    this.freeStack.push(col)
  }

  setChainHash(col: number, hi: bigint, lo: bigint): void {
    this.check(col)
    if (this.state[col] === FREE) throw new Error(`setChainHash(${col}): column is free`)
    this.chainHash[col * 2] = BigInt.asUintN(64, hi)
    this.chainHash[col * 2 + 1] = BigInt.asUintN(64, lo)
  }

  getChainHash(col: number): PageChainHash {
    this.check(col)
    return { hi: this.chainHash[col * 2], lo: this.chainHash[col * 2 + 1] }
  }

  stateOf(col: number): PageColumnState {
    this.check(col)
    const s = this.state[col]
    return s === FREE ? 'free' : s === COLD ? 'cold' : 'referenced'
  }

  liveRefCount(col: number): number {
    this.check(col)
    return this.liveRefs[col]
  }

  isPooled(col: number): boolean {
    this.check(col)
    return this.pooled[col] === 1
  }

  isPinned(col: number): boolean {
    this.check(col)
    return this.pinned[col] === 1
  }

  counts(): PageColumnCounts {
    let free = 0, cold = 0, referenced = 0
    for (let c = 0; c < this.capacity; c++) {
      if (this.state[c] === FREE) free++
      else if (this.state[c] === COLD) cold++
      else referenced++
    }
    return { free, cold, referenced }
  }

  totalLiveRefs(): number {
    let sum = 0
    for (let c = 0; c < this.capacity; c++) sum += this.liveRefs[c]
    return sum
  }

  /** Copy of the free stack, for teardown assertions. Free entries are exact
   *  (never stale): only alloc pops them and no op frees a column twice. */
  freeSnapshot(): number[] {
    return this.freeStack.slice()
  }
}
