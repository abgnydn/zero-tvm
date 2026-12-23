/**
 * UNIT TESTS — page-column pool allocator (docs/PAGING_PLAN.md §3.2).
 *
 * The allocator's failure modes are silent: a column handed out while a pooled
 * entry still names it makes a later attach read a stranger's context with a
 * valid chain hash. These tests pin the partition and the lifecycle:
 *
 *   - every column is exactly one of free / cold / referenced;
 *   - liveRefs and pooled are independent (a pooled column with a live ref is
 *     referenced, not cold/free);
 *   - refcounts sum to the live references (alloc = 1, retain +1, release -1);
 *   - evict never frees a pinned or live column, alloc skips pinned cold ones;
 *   - double release throws, and teardown returns every column to free.
 *
 * The seeded property test runs thousands of random
 * alloc/retain/release/markPooled/pin/unpin/evict/setHash operations and
 * re-checks the full state after every one. Deleting the pinned-cold skip in
 * alloc() makes it fail within a few hundred operations.
 */

import { describe, expect, it } from 'vitest'
import { PageColumnPool } from '../../src/zero-tvm/page-column-pool.js'

/** Deterministic PRNG — the house mulberry32 from tests/kernels/run.mjs. */
function mulberry32(seed: number): () => number {
  return () => {
    seed |= 0
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

describe('PageColumnPool explicit contracts', () => {
  it('starts with every column free and allocates distinct referenced columns, then null', () => {
    const pool = new PageColumnPool(3)
    expect(pool.counts()).toEqual({ free: 3, cold: 0, referenced: 0 })
    expect(pool.freeSnapshot()).toHaveLength(3)
    const a = pool.alloc()
    const b = pool.alloc()
    const c = pool.alloc()
    expect(new Set([a, b, c]).size).toBe(3)
    for (const col of [a!, b!, c!]) {
      expect(pool.stateOf(col)).toBe('referenced')
      expect(pool.liveRefCount(col)).toBe(1)
      expect(pool.isPooled(col)).toBe(false)
    }
    expect(pool.alloc()).toBeNull()
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 3 })
  })

  it('keeps liveRefs and pooled independent — a pooled column with a live ref is not reclaimable', () => {
    const pool = new PageColumnPool(1)
    const col = pool.alloc()!
    pool.markPooled(col)
    pool.retain(col) // refs 2
    pool.release(col) // refs 1 — NOT cold, NOT free
    expect(pool.stateOf(col)).toBe('referenced')
    expect(pool.liveRefCount(col)).toBe(1)
    expect(pool.isPooled(col)).toBe(true)
    expect(pool.alloc()).toBeNull()
    expect(pool.evict(col)).toBe(false)
    pool.release(col) // refs 0 → cold (pooled)
    expect(pool.stateOf(col)).toBe('cold')
    expect(pool.liveRefCount(col)).toBe(0)
    expect(pool.isPooled(col)).toBe(true)
    expect(pool.alloc()).toBe(col) // reclaims the cold column, clearing ownership
    expect(pool.isPooled(col)).toBe(false)
    expect(pool.liveRefCount(col)).toBe(1)
  })

  it('alloc skips a pinned cold column; evict refuses it until unpinned', () => {
    const pool = new PageColumnPool(2)
    const a = pool.alloc()!
    const b = pool.alloc()!
    pool.markPooled(a)
    pool.markPooled(b)
    pool.release(a)
    pool.release(b) // both cold; coldStack has a then b
    pool.pin(a)
    expect(pool.counts()).toEqual({ free: 0, cold: 2, referenced: 0 })
    expect(pool.alloc()).toBe(b) // skips pinned a
    expect(pool.alloc()).toBeNull() // only pinned a remains
    expect(pool.evict(a)).toBe(false)
    pool.unpin(a)
    expect(pool.evict(a)).toBe(true)
    expect(pool.alloc()).toBe(a)
    expect(pool.counts()).toEqual({ free: 0, cold: 0, referenced: 2 })
  })

  it('evict never frees a referenced or free column', () => {
    const pool = new PageColumnPool(1)
    const col = pool.alloc()!
    expect(pool.evict(col)).toBe(false) // referenced
    pool.markPooled(col)
    pool.release(col)
    expect(pool.evict(col)).toBe(true) // cold
    expect(pool.evict(col)).toBe(false) // already free
    expect(pool.stateOf(col)).toBe('free')
  })

  it('throws on double release, retain/markPooled/pin/setHash of a free column, bad ids', () => {
    const pool = new PageColumnPool(1)
    const col = pool.alloc()!
    pool.release(col)
    expect(() => pool.release(col)).toThrow(/double release/)
    expect(() => pool.retain(col)).toThrow(/free/)
    expect(() => pool.markPooled(col)).toThrow(/free/)
    expect(() => pool.pin(col)).toThrow(/free/)
    expect(() => pool.setChainHash(col, 1n, 2n)).toThrow(/free/)
    expect(() => pool.stateOf(1)).toThrow(/outside/)
    expect(() => pool.stateOf(-1)).toThrow(/outside/)
  })

  it('hands out columns in the requested order (ascending default, descending for reverse-allocation gates)', () => {
    const asc = new PageColumnPool(4)
    const desc = new PageColumnPool(4, 'descending')
    expect(asc.order).toBe('ascending')
    expect(desc.order).toBe('descending')
    expect([asc.alloc(), asc.alloc(), asc.alloc(), asc.alloc()]).toEqual([0, 1, 2, 3])
    expect([desc.alloc(), desc.alloc(), desc.alloc(), desc.alloc()]).toEqual([3, 2, 1, 0])
    expect(asc.alloc()).toBeNull()
    expect(desc.alloc()).toBeNull()
    expect(asc.counts()).toEqual({ free: 0, cold: 0, referenced: 4 })
    expect(desc.counts()).toEqual({ free: 0, cold: 0, referenced: 4 })
    expect(() => new PageColumnPool(1, 'sideways' as never)).toThrow(/order/)
  })

  it('keeps chainHash while owned/cold and clears it when freed or reallocated', () => {
    const pool = new PageColumnPool(1)
    const col = pool.alloc()!
    pool.setChainHash(col, 0x1234n, 0x5678n)
    expect(pool.getChainHash(col)).toEqual({ hi: 0x1234n, lo: 0x5678n })
    pool.markPooled(col)
    pool.release(col) // cold keeps the hash
    expect(pool.getChainHash(col)).toEqual({ hi: 0x1234n, lo: 0x5678n })
    expect(pool.alloc()).toBe(col) // reclaimed → fresh column, hash cleared
    expect(pool.getChainHash(col)).toEqual({ hi: 0n, lo: 0n })
    pool.setChainHash(col, 0xabcdn, 0xef01n)
    pool.release(col) // unpooled → free clears
    expect(pool.getChainHash(col)).toEqual({ hi: 0n, lo: 0n })
  })
})

/** Shadow model check against the pool. Throws with full context on mismatch
 *  (plain throw keeps 10k-step runs fast; the test still fails loudly). */
function verify(
  pool: PageColumnPool,
  refs: Int32Array,
  pooled: Uint8Array,
  pinned: Uint8Array,
  hashHi: bigint[],
  hashLo: bigint[],
  where: string,
): void {
  const cap = pool.capacity
  let sFree = 0, sCold = 0, sRef = 0, sRefs = 0
  for (let c = 0; c < cap; c++) {
    const want = refs[c] > 0 ? 'referenced' : pooled[c] ? 'cold' : 'free'
    if (want === 'free') sFree++
    else if (want === 'cold') sCold++
    else sRef++
    sRefs += refs[c]
    const got = pool.stateOf(c)
    if (got !== want) throw new Error(`${where}: column ${c} state ${got}, shadow ${want}`)
    if (pool.liveRefCount(c) !== refs[c]) {
      throw new Error(`${where}: column ${c} liveRefs ${pool.liveRefCount(c)}, shadow ${refs[c]}`)
    }
    if (pool.isPooled(c) !== (pooled[c] === 1)) {
      throw new Error(`${where}: column ${c} pooled ${pool.isPooled(c)}, shadow ${pooled[c] === 1}`)
    }
    if (pool.isPinned(c) !== (pinned[c] === 1)) {
      throw new Error(`${where}: column ${c} pinned ${pool.isPinned(c)}, shadow ${pinned[c] === 1}`)
    }
    const h = pool.getChainHash(c)
    if (h.hi !== hashHi[c] || h.lo !== hashLo[c]) {
      throw new Error(`${where}: column ${c} hash (${h.hi},${h.lo}), shadow (${hashHi[c]},${hashLo[c]})`)
    }
  }
  const counts = pool.counts()
  if (counts.free !== sFree || counts.cold !== sCold || counts.referenced !== sRef) {
    throw new Error(`${where}: counts ${JSON.stringify(counts)}, shadow {${sFree},${sCold},${sRef}}`)
  }
  if (pool.totalLiveRefs() !== sRefs) {
    throw new Error(`${where}: totalLiveRefs ${pool.totalLiveRefs()}, shadow ${sRefs}`)
  }
}

function runProperty(seed: number, capacity: number, steps: number): void {
  const rng = mulberry32(seed)
  const pool = new PageColumnPool(capacity)
  const refs = new Int32Array(capacity)
  const pooled = new Uint8Array(capacity)
  const pinned = new Uint8Array(capacity)
  const hashHi: bigint[] = Array.from({ length: capacity }, () => 0n)
  const hashLo: bigint[] = Array.from({ length: capacity }, () => 0n)
  const all = Array.from({ length: capacity }, (_, i) => i)
  const any = (): number => all[Math.floor(rng() * capacity)]

  const doRelease = (c: number, where: string): void => {
    if (refs[c] <= 0) {
      expect(() => pool.release(c), `${where}: release(${c}) should throw`).toThrow(/double release/)
      return
    }
    try { pool.release(c) } catch (e) {
      throw new Error(`${where}: release(${c}) threw: ${(e as Error).message}`)
    }
    refs[c] -= 1
    if (refs[c] === 0) {
      if (pooled[c]) {
        // stays pooled → cold; hash and pin persist
      } else {
        pinned[c] = 0
        hashHi[c] = 0n
        hashLo[c] = 0n
      }
    }
  }

  for (let step = 0; step < steps; step++) {
    const roll = rng()
    const where = `seed=${seed} cap=${capacity} step=${step}`
    if (roll < 0.24) {
      // alloc
      const freeCols = all.filter((c) => refs[c] === 0 && pooled[c] === 0)
      const coldCols = all.filter((c) => refs[c] === 0 && pooled[c] === 1 && pinned[c] === 0)
      const got = pool.alloc()
      if (freeCols.length > 0) {
        if (got === null || !freeCols.includes(got)) {
          throw new Error(`${where}: alloc returned ${got} with free columns available`)
        }
      } else if (coldCols.length > 0) {
        if (got === null || !coldCols.includes(got)) {
          throw new Error(`${where}: alloc returned ${got} with unpinned cold columns available`)
        }
      } else if (got !== null) {
        throw new Error(`${where}: alloc returned ${got} from a full pool`)
      }
      if (got !== null) {
        refs[got] = 1
        pooled[got] = 0
        pinned[got] = 0
        hashHi[got] = 0n
        hashLo[got] = 0n
      }
    } else if (roll < 0.48) {
      // release (bias to columns that actually have refs, but sometimes test a zero one)
      const withRefs = all.filter((c) => refs[c] > 0)
      const target = withRefs.length > 0 && rng() < 0.9 ? withRefs[Math.floor(rng() * withRefs.length)] : any()
      doRelease(target, where)
    } else if (roll < 0.60) {
      // retain
      const owned = all.filter((c) => refs[c] > 0 || pooled[c] === 1)
      if (owned.length > 0 && rng() < 0.9) {
        const c = owned[Math.floor(rng() * owned.length)]
        pool.retain(c)
        refs[c] += 1
      } else {
        const c = any()
        if (refs[c] > 0 || pooled[c] === 1) {
          pool.retain(c); refs[c] += 1
        } else {
          expect(() => pool.retain(c), `${where}: retain(${c}) on free`).toThrow(/free/)
        }
      }
    } else if (roll < 0.68) {
      // markPooled
      const owned = all.filter((c) => refs[c] > 0 || pooled[c] === 1)
      const c = owned.length > 0 && rng() < 0.9 ? owned[Math.floor(rng() * owned.length)] : any()
      if (refs[c] > 0 || pooled[c] === 1) {
        pool.markPooled(c); pooled[c] = 1
      } else {
        expect(() => pool.markPooled(c), `${where}: markPooled(${c}) on free`).toThrow(/free/)
      }
    } else if (roll < 0.76) {
      // pin (bias to cold columns so the alloc/evict protection is exercised)
      const cold = all.filter((c) => refs[c] === 0 && pooled[c] === 1)
      const owned = all.filter((c) => refs[c] > 0 || pooled[c] === 1)
      let c: number
      if (cold.length > 0 && rng() < 0.7) c = cold[Math.floor(rng() * cold.length)]
      else if (owned.length > 0 && rng() < 0.9) c = owned[Math.floor(rng() * owned.length)]
      else c = any()
      if (refs[c] > 0 || pooled[c] === 1) {
        pool.pin(c); pinned[c] = 1
      } else {
        expect(() => pool.pin(c), `${where}: pin(${c}) on free`).toThrow(/free/)
      }
    } else if (roll < 0.81) {
      // unpin
      const p = all.filter((c) => pinned[c] === 1)
      if (p.length > 0) {
        const c = p[Math.floor(rng() * p.length)]
        pool.unpin(c); pinned[c] = 0
      }
    } else if (roll < 0.92) {
      // evict
      const c = any()
      const expected = refs[c] === 0 && pooled[c] === 1 && pinned[c] === 0
      const got = pool.evict(c)
      if (got !== expected) throw new Error(`${where}: evict(${c}) returned ${got}, expected ${expected}`)
      if (got) {
        refs[c] = 0; pooled[c] = 0; pinned[c] = 0; hashHi[c] = 0n; hashLo[c] = 0n
      }
    } else {
      // setChainHash
      const owned = all.filter((c) => refs[c] > 0 || pooled[c] === 1)
      if (owned.length > 0 && rng() < 0.9) {
        const c = owned[Math.floor(rng() * owned.length)]
        const hi = BigInt(Math.floor(rng() * 0xffffffff)) << 32n | BigInt(Math.floor(rng() * 0xffffffff))
        const lo = BigInt(Math.floor(rng() * 0xffffffff)) << 32n | BigInt(Math.floor(rng() * 0xffffffff))
        pool.setChainHash(c, hi, lo)
        hashHi[c] = BigInt.asUintN(64, hi)
        hashLo[c] = BigInt.asUintN(64, lo)
      } else {
        const c = any()
        if (refs[c] > 0 || pooled[c] === 1) {
          const hi = BigInt(Math.floor(rng() * 0xffffffff))
          pool.setChainHash(c, hi, 0n); hashHi[c] = hi; hashLo[c] = 0n
        } else {
          expect(() => pool.setChainHash(c, 1n, 1n), `${where}: setChainHash(${c}) on free`).toThrow(/free/)
        }
      }
    }
    verify(pool, refs, pooled, pinned, hashHi, hashLo, where)
  }

  // Teardown: drop every live ref, unpin everything, evict every cold column.
  for (let c = 0; c < capacity; c++) {
    while (refs[c] > 0) doRelease(c, `teardown seed=${seed}`)
    pinned[c] = 0
  }
  for (let c = 0; c < capacity; c++) {
    if (pool.stateOf(c) === 'cold') {
      pool.unpin(c)
      if (!pool.evict(c)) throw new Error(`teardown seed=${seed}: evict(${c}) failed`)
      pooled[c] = 0
      hashHi[c] = 0n
      hashLo[c] = 0n
    }
  }
  verify(pool, refs, pooled, pinned, hashHi, hashLo, `teardown seed=${seed}`)
  expect(pool.counts().free, `seed=${seed} teardown free count`).toBe(capacity)
  const snap = pool.freeSnapshot()
  expect(snap, `seed=${seed} free stack length`).toHaveLength(capacity)
  expect(new Set(snap).size, `seed=${seed} free stack unique`).toBe(capacity)
  for (const c of snap) expect(pool.stateOf(c)).toBe('free')
  // And the drained pool really hands every column out once, then null.
  const got = new Set<number>()
  for (let i = 0; i < capacity; i++) {
    const c = pool.alloc()
    expect(c, `seed=${seed} alloc ${i} after teardown`).not.toBeNull()
    got.add(c!)
  }
  expect(got.size).toBe(capacity)
  expect(pool.alloc()).toBeNull()
}

describe('PageColumnPool seeded property test (PAGING_PLAN §3.2)', () => {
  it('holds every invariant across 12k random ops (seed 1, cap 16)', () => {
    runProperty(1, 16, 12000)
  })
  it('holds every invariant across 12k random ops (seed 7, cap 16)', () => {
    runProperty(7, 16, 12000)
  })
  it('holds every invariant under constant pressure (seed 99, cap 4, 8k ops)', () => {
    runProperty(99, 4, 8000)
  })
})
