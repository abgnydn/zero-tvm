/**
 * AUTO-BRANCH — PAGING_PLAN §3.11: pure policy for automatic branch
 * retention and resident switching inside generatePipelined.
 *
 * The resident pool (§3.4–§3.10) gives an engine every primitive to keep a
 * prefix across a branch: captureEntry() freezes the absorbed prefix into
 * page-columns, registerResidentEntry()/lookupResidentPrefix() prove and share
 * page-aligned prefixes, attachResidentPrefix() re-attaches them by reference.
 * Nothing used them automatically, so a prompt that diverged from the absorbed
 * record rewrote the suffix in place and destroyed the discarded branch; an
 * agent exploring a second tool path paid full price to come back to the first.
 *
 * This planner decides, from the engine state BEFORE the first write:
 *
 *  1. RETAIN a discarded branch — when the incoming prompt leaves at least
 *     one page (`pageSize` tokens) of the current absorbed prefix that the
 *     in-place rewrite would overwrite, the current state is frozen
 *     into a resident entry (if its mapped pages are a clean whole-prefix
 *     map and it is not already represented by a registered entry). Capturing
 *     empties the engine, so the prompt is then re-attached from the resident
 *     index at its longest proven page-aligned prefix. Retained branches are
 *     bounded by AUTO_BRANCH_MAX_ENTRIES and evicted least-recently-used
 *     (pickAutoBranchVictim).
 *
 *  2. EVADE the attached floor — an attached sequence refuses writes below
 *     `attachedFloor` (the shared prefix boundary). Without auto-branch that
 *     is a hard throw; here the state is captured (when eligible) or detached
 *     and the prompt is re-attached from the resident index, never rewriting
 *     shared pages.
 *
 *  3. REVISIT a longer branch — even without discarding enough to capture, a
 *     resident entry may prove a LONGER page-aligned prefix of the prompt
 *     than the current sequence can reuse in place (a page-aligned revisit);
 *     the engine drops its own mapping (after capture when wanted) and attaches
 *     that entry instead.
 *
 * Eligibility rules the caller enforces: whole-model pure-attention specs
 * with prefixReuse on and a page table (hybrids, MLA and pipeline stages never
 * reach here — resident entries refuse them).
 */

export const AUTO_BRANCH_MAX_ENTRIES = 4

/**
 * Query-flag policy shared by every surface that enables autoBranch
 * (agent-host and chat-flow): on by default, `?branch=0` opts out.
 */
export function autoBranchFlagFromSearch(search: string): boolean {
  return new URLSearchParams(search).get('branch') !== '0'
}

export interface AutoBranchInput {
  pageSize: number
  /** Absorbed record valid AND non-empty would still be captured only if its
   *  mapped pages are exactly the whole-prefix map; pass the raw pre-state. */
  absorbedValid: boolean
  absorbedLength: number
  /** Longest common prefix of prompt vs absorbed (tokens). */
  lcp: number
  promptLen: number
  /** Logical pages the sequence table currently maps. */
  mappedPages: number
  /** Shared-prefix boundary of the current attached sequence (0 = not attached). */
  attachedFloor: number
  /** What the engine would reuse in place without auto-branch (computeReuseStart). */
  inPlaceStart: number
  /** Full blocks a resident entry can prove for the prompt (lookup blocks, 0 none). */
  promptMatchBlocks: number
  /** True when a registered entry already proves the current absorbed prefix's
   *  full blocks — capturing it again would only add a duplicate tail. */
  alreadyRepresented: boolean
}

export type AutoBranchReason =
  | 'none'
  | 'retain-discarded'
  | 'escape-attached-floor'
  | 'better-resident-prefix'

export interface AutoBranchPlan {
  /** Capture the current absorbed prefix into the resident registry first. */
  capture: boolean
  /** The engine must be emptied (capture or detach) and re-attached from the
   *  resident index instead of reusing the current sequence in place. */
  switch: boolean
  /** Page-aligned tokens the resident index can attach for the prompt,
   *  clamped to leave at least one prompt token to run (0 = none). */
  attachTokens: number
  reason: AutoBranchReason
}

/** Pure decision. Never throws; the caller owns the registry/capture calls. */
export function planAutoBranch(i: AutoBranchInput): AutoBranchPlan {
  const pageSize = i.pageSize
  if (!Number.isInteger(pageSize) || pageSize <= 0) {
    throw new RangeError(`planAutoBranch: pageSize must be a positive integer, got ${pageSize}`)
  }
  // One page is the attach granularity: a sub-page divergence rounds down to
  // the same shared prefix anyway, so retaining it would only churn the cap.
  const minDiscard = pageSize
  const absorbOk = i.absorbedValid && i.absorbedLength > 0
  const discarded = absorbOk ? Math.max(0, i.absorbedLength - Math.min(i.lcp, i.absorbedLength)) : 0
  const diverged = absorbOk && i.lcp < i.absorbedLength
  const floorEscape = i.attachedFloor > 0 && i.lcp < i.attachedFloor

  // A capture is only legal when the mapped pages are EXACTLY the absorbed
  // prefix's page span (captureEntry's invariant); a sequence whose map has
  // stray pages beyond a shorter absorbed prefix cannot be captured whole.
  const pagesNeeded = Math.ceil(i.absorbedLength / pageSize)
  const captureEligible = absorbOk
    && i.mappedPages === pagesNeeded
    && Math.floor(i.absorbedLength / pageSize) >= 1

  const maxAttachBlocks = i.promptLen > 1 ? Math.floor((i.promptLen - 1) / pageSize) : 0
  const attachBlocks = Math.max(0, Math.min(Math.max(0, i.promptMatchBlocks), maxAttachBlocks))
  const attachTokens = attachBlocks * pageSize

  const discardRetention = diverged && discarded >= minDiscard
  const retain = captureEligible && !i.alreadyRepresented && (discardRetention || floorEscape)
  if (retain) {
    return {
      capture: true,
      switch: true,
      attachTokens,
      reason: discardRetention ? 'retain-discarded' : 'escape-attached-floor',
    }
  }
  if (floorEscape) {
    // Cannot stay attached (would rewrite shared pages) and cannot capture:
    // drop this sequence's mapping and re-attach whatever the index proves.
    return { capture: false, switch: true, attachTokens, reason: 'escape-attached-floor' }
  }
  if (attachTokens > 0 && attachTokens > i.inPlaceStart) {
    return { capture: false, switch: true, attachTokens, reason: 'better-resident-prefix' }
  }
  return { capture: false, switch: false, attachTokens, reason: 'none' }
}

/**
 * Least-recently-used auto-captured entry for cap enforcement: the lowest
 * last-attach tick; ties break by id (deterministic). Entries whose lastUsed
 * lookup returns undefined (already gone from the registry) are skipped by the
 * caller's cleanup; returns null when no candidate has a tick.
 */
export function pickAutoBranchVictim(
  ids: Iterable<string>,
  lastUsedOf: (id: string) => number | undefined,
): { id: string; tick: number } | null {
  let best: { id: string; tick: number } | null = null
  for (const id of ids) {
    const tick = lastUsedOf(id)
    if (tick === undefined) continue
    if (best === null || tick < best.tick || (tick === best.tick && id < best.id)) {
      best = { id, tick }
    }
  }
  return best
}
