// STOP TOKEN IDS per chat template — the policy add-model applies to a
// detected checkpoint, pinned offline.
//
// Gemma 3's chat template closes an assistant turn with `<end_of_turn>`.
// mlx-community/gemma-3-4b-it-4bit's generation_config.json lists
// eos_token_id [1, 106] (fetched 2026-12-28): 1 is `<eos>`, 106 is
// `<end_of_turn>` (its added_tokens_decoder). gemma-3-1b-it-4bit lists only
// eos_token_id 1 in config.json and ships no generation_config, so config
// alone gives a stop set that never fires at the turn boundary — chat would
// keep generating a hallucinated next turn until the context budget runs out.

import { describe, expect, it } from 'vitest'
import { stopIdsForTemplate } from '../../src/compiler/constraints.ts'

const added = (ids: Record<string, number>) => (content: string) => ids[content] ?? null

describe('stopIdsForTemplate', () => {
  it('adds Gemma 3 <end_of_turn> (106) to config eos so a turn ends', () => {
    const stops = stopIdsForTemplate('gemma', [1], added({ '<eos>': 1, '<end_of_turn>': 106 }))
    expect(stops).toContain(106)
    expect(stops).toContain(1)
    expect(new Set(stops).size).toBe(stops.length)
  })

  it('finds the Gemma stop from the tokenizer when config eos is absent', () => {
    expect(stopIdsForTemplate('gemma', [], added({ '<end_of_turn>': 106 }))).toEqual([106])
  })

  it('falls back to config eos when the Gemma tokenizer has no <end_of_turn>', () => {
    expect(stopIdsForTemplate('gemma', [1], added({}))).toEqual([1])
  })

  it('dedupes when config eos already includes <end_of_turn> (gemma-3-4b shape)', () => {
    // gemma-3-4b-it generation_config.json lists eos_token_id [1, 106] and
    // the tokenizer also reports <end_of_turn> 106 — one stop id, not two.
    expect(stopIdsForTemplate('gemma', [1, 106], added({ '<eos>': 1, '<end_of_turn>': 106 })))
      .toEqual([106, 1])
  })

  it('keeps the ChatML (all three generations) and Llama-3 added-token mapping', () => {
    const chatmlAdded = added({ '<|im_end|>': 151645, '<|endoftext|>': 151643 })
    expect(stopIdsForTemplate('chatml', [999], chatmlAdded)).toEqual([151645, 151643])
    expect(stopIdsForTemplate('chatml-q35', [999], chatmlAdded)).toEqual([151645, 151643])
    expect(stopIdsForTemplate('chatml-q38', [999], chatmlAdded)).toEqual([151645, 151643])
    expect(stopIdsForTemplate('llama3', [], added({ '<|eot_id|>': 128009, '<|end_of_text|>': 128001 })))
      .toEqual([128009, 128001])
  })

  it('falls back to config eos when the template specials are missing', () => {
    expect(stopIdsForTemplate('llama3', [2], added({}))).toEqual([2])
    expect(stopIdsForTemplate('chatml', [151645], added({}))).toEqual([151645])
  })

  it('returns config eos for templates with no special stop mapping', () => {
    const eos = [1, 2]
    const out = stopIdsForTemplate('deepseek', eos, added({}))
    expect(out).toEqual([1, 2])
    expect(out).not.toBe(eos)
  })
})
