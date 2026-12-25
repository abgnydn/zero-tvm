/**
 * UNIT TESTS — PAGING_PLAN §3.11 auto-branch planner (src/zero-tvm/auto-branch.ts).
 *
 * These pin the decision rules before the GPU gate exercises the engine wiring:
 * branch retention threshold, capture eligibility, attached-floor escape,
 * page-aligned resident revisit, leave-one-token clamping and LRU victim pick.
 */

import { describe, expect, it } from 'vitest'
import {
  AUTO_BRANCH_MAX_ENTRIES,
  autoBranchFlagFromSearch,
  pickAutoBranchVictim,
  planAutoBranch,
  type AutoBranchInput,
} from '../../src/zero-tvm/auto-branch.js'

const PAGE = 16

const base = (over: Partial<AutoBranchInput> = {}): AutoBranchInput => ({
  pageSize: PAGE,
  absorbedValid: true,
  absorbedLength: 103, // 6 full blocks + 7-token tail → 7 mapped pages
  lcp: 64,
  promptLen: 112,
  mappedPages: 7,
  attachedFloor: 0,
  inPlaceStart: 64,
  promptMatchBlocks: 4, // 64 tokens match the resident index
  alreadyRepresented: false,
  ...over,
})

describe('planAutoBranch (§3.11)', () => {
  it('retains a discarded branch when at least one page would be overwritten', () => {
    const p = planAutoBranch(base())
    expect(p).toEqual({
      capture: true, switch: true, attachTokens: 64, reason: 'retain-discarded',
    })
    // Exactly one page of discarded suffix still qualifies.
    const edge = planAutoBranch(base({
      absorbedLength: 80, mappedPages: 5, lcp: 64, inPlaceStart: 64,
      promptMatchBlocks: 5, promptLen: 96,
    }))
    expect(edge.capture).toBe(true)
    expect(edge.reason).toBe('retain-discarded')
    expect(edge.attachTokens).toBe(80)
  })

  it('does not retain a sub-page divergence and keeps the in-place start', () => {
    const p = planAutoBranch(base({
      lcp: 96, inPlaceStart: 96, promptMatchBlocks: 6,
    }))
    expect(p).toEqual({ capture: false, switch: false, attachTokens: 96, reason: 'none' })
  })

  it('does not capture when the mapped pages are not exactly the absorbed page span', () => {
    const p = planAutoBranch(base({
      mappedPages: 8, promptMatchBlocks: 6, promptLen: 120,
    }))
    expect(p.capture).toBe(false)
    expect(p.switch).toBe(true)
    expect(p.reason).toBe('better-resident-prefix')
    expect(p.attachTokens).toBe(96)
    // Fewer than one full block is never a capturable entry.
    const tiny = planAutoBranch(base({
      absorbedLength: 10, mappedPages: 1, lcp: 0, inPlaceStart: 0,
      promptMatchBlocks: 0, promptLen: 80,
    }))
    expect(tiny).toEqual({ capture: false, switch: false, attachTokens: 0, reason: 'none' })
  })

  it('captures on escape from the attached floor even below the discard threshold', () => {
    const p = planAutoBranch(base({
      lcp: 80, inPlaceStart: 80, attachedFloor: 96, promptMatchBlocks: 5, promptLen: 120,
    }))
    // 103 - 80 = 23 ≥ 16 here; push lcp to 92 so discard is 11 (< 16) but still
    // below the 96-token attached floor.
    expect(p.capture).toBe(true)
    expect(p.reason).toBe('retain-discarded')
    const small = planAutoBranch(base({
      lcp: 90, inPlaceStart: 90, attachedFloor: 96, promptMatchBlocks: 5, promptLen: 120,
    }))
    expect(small).toEqual({
      capture: true, switch: true, attachTokens: 80, reason: 'escape-attached-floor',
    })
  })

  it('switches without capture when attached-floor escape cannot capture', () => {
    const ineligible = planAutoBranch(base({
      lcp: 90, inPlaceStart: 90, attachedFloor: 96, mappedPages: 8, promptMatchBlocks: 5, promptLen: 120,
    }))
    expect(ineligible).toEqual({
      capture: false, switch: true, attachTokens: 80, reason: 'escape-attached-floor',
    })
    const represented = planAutoBranch(base({
      lcp: 90, inPlaceStart: 90, attachedFloor: 96, alreadyRepresented: true, promptMatchBlocks: 5, promptLen: 120,
    }))
    expect(represented).toEqual({
      capture: false, switch: true, attachTokens: 80, reason: 'escape-attached-floor',
    })
  })

  it('revisits a longer resident branch without capturing on a small divergence', () => {
    const p = planAutoBranch(base({
      absorbedLength: 70, mappedPages: 5, lcp: 64, inPlaceStart: 64, promptMatchBlocks: 6, promptLen: 120,
    }))
    expect(p).toEqual({
      capture: false, switch: true, attachTokens: 96, reason: 'better-resident-prefix',
    })
  })

  it('skips duplicate capture when the absorbed prefix is already represented', () => {
    const p = planAutoBranch(base({ alreadyRepresented: true, promptMatchBlocks: 6 }))
    expect(p).toEqual({
      capture: false, switch: true, attachTokens: 96, reason: 'better-resident-prefix',
    })
  })

  it('does not switch when the resident prefix is no better than in-place reuse', () => {
    const p = planAutoBranch(base({
      lcp: 100, inPlaceStart: 100, promptMatchBlocks: 6, promptLen: 120,
    }))
    expect(p).toEqual({ capture: false, switch: false, attachTokens: 96, reason: 'none' })
  })

  it('clamps the attach length to leave at least one prompt token to run', () => {
    const exact = planAutoBranch(base({
      absorbedValid: false, absorbedLength: 0, mappedPages: 0, lcp: 0,
      inPlaceStart: 0, promptMatchBlocks: 6, promptLen: 96,
    }))
    expect(exact).toEqual({
      capture: false, switch: true, attachTokens: 80, reason: 'better-resident-prefix',
    })
    const single = planAutoBranch(base({
      absorbedValid: false, absorbedLength: 0, mappedPages: 0, lcp: 0,
      inPlaceStart: 0, promptMatchBlocks: 1, promptLen: 1,
    }))
    expect(single.switch).toBe(false)
    expect(single.attachTokens).toBe(0)
  })

  it('an invalid absorbed record never captures but may attach a resident prefix', () => {
    const p = planAutoBranch(base({
      absorbedValid: false, lcp: 0, inPlaceStart: 0, promptMatchBlocks: 6, promptLen: 112,
    }))
    expect(p).toEqual({
      capture: false, switch: true, attachTokens: 96, reason: 'better-resident-prefix',
    })
    const empty = planAutoBranch(base({
      absorbedValid: false, lcp: 0, inPlaceStart: 0, promptMatchBlocks: 0, promptLen: 112,
    }))
    expect(empty).toEqual({ capture: false, switch: false, attachTokens: 0, reason: 'none' })
  })

  it('rejects a non-positive page size', () => {
    expect(() => planAutoBranch(base({ pageSize: 0 }))).toThrow(/pageSize/)
    expect(() => planAutoBranch(base({ pageSize: -16 }))).toThrow(/pageSize/)
  })
})

describe('autoBranchFlagFromSearch (§3.13 shared wiring)', () => {
  it('defaults on and opts out only on ?branch=0', () => {
    expect(autoBranchFlagFromSearch('')).toBe(true)
    expect(autoBranchFlagFromSearch('?model=qwen3')).toBe(true)
    expect(autoBranchFlagFromSearch('?branch=0')).toBe(false)
    expect(autoBranchFlagFromSearch('?model=llama32&branch=0')).toBe(false)
    expect(autoBranchFlagFromSearch('?branch=1')).toBe(true)
  })
})

describe('pickAutoBranchVictim (§3.11 cap eviction)', () => {
  it('bounds auto entries at four and picks the least-recently-used tick', () => {
    expect(AUTO_BRANCH_MAX_ENTRIES).toBe(4)
    const ticks = new Map([['auto:1', 5], ['auto:2', 2], ['auto:3', 9], ['auto:4', 4], ['auto:5', 7]])
    const v = pickAutoBranchVictim(ticks.keys(), (id) => ticks.get(id))
    expect(v).toEqual({ id: 'auto:2', tick: 2 })
  })

  it('breaks tick ties by id and skips entries missing from the registry', () => {
    const ticks = new Map<string, number>([['auto:9', 3], ['auto:2', 3], ['auto:5', 1]])
    const v = pickAutoBranchVictim(['auto:9', 'auto:7', 'auto:2', 'auto:5'],
      (id) => (id === 'auto:7' ? undefined : ticks.get(id)))
    expect(v).toEqual({ id: 'auto:5', tick: 1 })
    const tie = pickAutoBranchVictim(['auto:9', 'auto:2'], (id) => ticks.get(id))
    expect(tie).toEqual({ id: 'auto:2', tick: 3 })
    expect(pickAutoBranchVictim([], () => undefined)).toBeNull()
    expect(pickAutoBranchVictim(['missing'], () => undefined)).toBeNull()
  })
})
