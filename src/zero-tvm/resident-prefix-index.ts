/**
 * RESIDENT PREFIX MATCH — the chain-hash lookup that decides which resident
 * entry a prompt may attach (§3.6, over the manifest of §1.2 and columns of
 * §3.4/§3.5).
 *
 * PURE TYPESCRIPT — no GPUDevice, no DOM.
 *
 * HOW A MATCH IS PROVEN
 * ---------------------
 * Every registered entry's full pageSize-token blocks are inserted into a
 * fresh `PoolIndex` (prefix-pool.ts) under the chain root (the pool
 * fingerprint): h_0 = root, h_i = H(h_{i-1} ‖ ids[pageSize·(i-1)..pageSize·i)).
 * A prompt is
 * walked block by block until the first miss. The hash is the INDEX; the
 * stored block ids are the PROOF — `lookupPrefix` checks parent link and exact
 * ids at every hit, so a 128-bit collision degrades to a miss. Because each
 * block hash chains its parent, a prompt that diverges at token 900 of 1000
 * stops at the block containing token 900 and can never be served a later
 * block of the original conversation.
 *
 * The result is PAGE-ALIGNED: `tokens = blocks * pageSize`. A partial tail
 * page is never shared here (it is the copy-on-write tail of §3.4); a
 * divergence at a page boundary therefore costs nothing to attach, and a
 * divergence inside a page re-prefills that page's tokens privately.
 *
 * The manifest is rebuilt from the registry on every lookup: truncated or
 * evicted entries (§3.5) shrink or disappear here in the same tick, so the
 * walk can never hand out a column the registry no longer maps. When several
 * entries cover the matched blocks, the first registered owner in registry
 * order wins.
 */

import {
  chainBlockHash,
  createPoolIndex,
  insertPrefix,
  lookupPrefix,
  type Hash128,
  type PoolIndex,
  type PoolMissReason,
} from './prefix-pool.js'
import type { ResidentEntryPool } from './resident-entry-pool.js'
import type { ResidentEntry } from './sequence-page-table.js'

export interface ResidentPrefixMatch {
  /** Owning registered entry, or null when no block matched. */
  readonly entryId: string | null
  /** Matched full blocks. */
  readonly blocks: number
  /** `blocks * pageSize` — the page-aligned prefix length. */
  readonly tokens: number
  /** The owning entry's columns for logical pages 0..blocks-1. */
  readonly columns: number[]
  /** Prompt ids for the matched prefix (page-aligned, exact proof). */
  readonly ids: number[]
  /** h_1 … h_blocks of the walk. */
  readonly hashes: Hash128[]
  /** Where/why the walk stopped. */
  readonly reason: PoolMissReason
}

/** The registry's current entries as a chain-block manifest under `root`. */
export function buildResidentIndex(registry: ResidentEntryPool, root: Hash128): PoolIndex {
  const ix = createPoolIndex(registry.pageSize)
  for (const id of registry.ids()) {
    const rec = registry.get(id)!
    insertPrefix(ix, root, rec.ids)
  }
  return ix
}

/**
 * Longest page-aligned prefix of `promptIds` that a registered resident entry
 * can prove (chain hash in the manifest AND exact stored ids equal the prompt
 * at every block). Never serves past the first divergence.
 */
export function lookupResidentPrefix(
  registry: ResidentEntryPool,
  root: Hash128,
  promptIds: readonly number[],
): ResidentPrefixMatch {
  const empty = (reason: PoolMissReason): ResidentPrefixMatch => ({
    entryId: null, blocks: 0, tokens: 0, columns: [], ids: [], hashes: [], reason,
  })
  if (promptIds.length === 0 || registry.size === 0) return empty('unknown-block')

  const ix = buildResidentIndex(registry, root)
  const m = lookupPrefix(ix, root, promptIds)
  if (m.blocks === 0) return empty(m.reason)

  const tokens = m.blocks * registry.pageSize
  for (const id of registry.ids()) {
    const rec = registry.get(id)!
    if (rec.columns.length < m.blocks) continue
    // Exact-id proof: the manifest walk already compared each stored block,
    // and the owning entry must also carry the prompt's prefix literally —
    // an entry truncated since the manifest was read is skipped by columns.
    let ok = true
    for (let i = 0; i < tokens; i++) {
      if (rec.ids[i] !== promptIds[i]) { ok = false; break }
    }
    if (!ok) continue
    // Belt-and-braces: the entry's own leading chain hashes must equal the
    // walk's. (They do whenever rec.ids agrees — the root and pageSize are
    // shared — so this only rejects a manifest/entry desync.)
    let h = root
    for (let b = 0; b < m.blocks; b++) {
      h = chainBlockHash(h, rec.ids.slice(b * registry.pageSize, (b + 1) * registry.pageSize))
      if (h !== m.hashes[b]) { ok = false; break }
    }
    if (!ok) continue
    return {
      entryId: id,
      blocks: m.blocks,
      tokens,
      columns: rec.columns.slice(0, m.blocks),
      ids: promptIds.slice(0, tokens),
      hashes: m.hashes,
      reason: m.reason,
    }
  }
  // The walk proved blocks only the manifest knew; no registered entry maps
  // them any more (cannot happen synchronously — kept as a miss, never a
  // shorter column list than `blocks`).
  return empty('unknown-block')
}

/** The matched page-aligned prefix as a ResidentEntry ready for attachEntry
 *  (§3.4): full blocks only, no partial tail (page-aligned => hasTail false). */
export function matchToEntry(match: ResidentPrefixMatch): ResidentEntry {
  if (match.blocks === 0 || match.columns.length !== match.blocks) {
    throw new Error(`matchToEntry: match has ${match.blocks} block(s) and ${match.columns.length} column(s)`)
  }
  return { ids: [...match.ids], columns: [...match.columns] }
}
