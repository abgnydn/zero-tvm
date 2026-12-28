// THE FIRST-RUN NUDGE MUST NAME A MODEL THE ROSTER ACTUALLY OFFERS.
//
// The landing recommends the smallest verified chat model when a visitor is
// looking at a large, uncached model, and clicking that recommendation moves
// the roster to its card. Two things can silently break that:
//
//   1. ranking the raw SHIPPED_MODELS instead of the rendered GROUPS would
//      recommend a pending or local-only model whose card the roster hides
//      (or which production cannot boot), and
//   2. a size label the parser does not understand would be dropped from the
//      ranking rather than compared, picking the wrong "smallest".
//
// These pin the pick against the real roster without a GPU or a DOM.
import { describe, expect, it } from 'vitest'
import { GROUPS, smallestChatModel } from '../../src/landing.js'
import { LLAMA_3_2_1B_INSTRUCT_4BIT } from '../../src/compiler/model-spec.js'

describe('first-run pick', () => {
  it('names the smallest verified chat model and points at its real roster slot', () => {
    const rec = smallestChatModel()
    expect(rec).not.toBeNull()
    expect(rec!.param).toBe('llama32')
    expect(rec!.name).toBe('Llama-3.2-1B')
    expect(GROUPS[rec!.gi].variants[rec!.vi].spec.id).toBe(LLAMA_3_2_1B_INSTRUCT_4BIT.id)
    // No invented memory figure: a model whose branding carries no ramNote
    // must not grow one in the recommendation.
    expect(rec!.ramNote).toBe('')
  })

  it('never recommends a decision-only card and returns nothing when no chat models are offered', () => {
    const nonChat = GROUPS
      .map((g) => ({ name: g.name, variants: g.variants.filter((v) => v.spec.decisionOnly || v.spec.embeddingOnly) }))
      .filter((g) => g.variants.length > 0)
    expect(smallestChatModel(nonChat)).toBeNull()
    expect(smallestChatModel([])).toBeNull()
  })

  it('ranks by weights size independent of roster order', () => {
    const reversed = [...GROUPS].reverse().map((g) => ({ ...g, variants: [...g.variants].reverse() }))
    expect(smallestChatModel(reversed)?.param).toBe('llama32')
  })
})
