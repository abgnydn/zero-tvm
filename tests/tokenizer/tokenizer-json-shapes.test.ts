// createTokenizer must survive vocabularies larger than V8's argument limit.
//
// Gemma 3's tokenizer.json carries a 262,144-entry vocab (and 514,906 merges).
// `Math.max(...Object.values(vocab))` spreads every id as a call argument and
// dies with RangeError: Maximum call stack size exceeded before a single
// token is encoded — the first thing that happens when loading a Gemma 3
// tokenizer through the SentencePiece path (loadTokenizerFor -> tokenizer.ts).
// This fixture builds a synthetic vocab of the same size without committing a
// 33 MB tokenizer.json, so the crash is caught offline.

import { describe, expect, test, vi } from 'vitest'

vi.mock('../../src/zero-tvm/weight-loader.js', () => ({
  PHI3_MODEL_BASE: 'https://example.invalid/',
}))

const { createTokenizer } = await import('../../src/zero-tvm/tokenizer.js')

describe('createTokenizer on a large vocab', () => {
  test('builds and encodes/decodes with 262,144 vocab entries instead of overflowing', () => {
    const vocab: Record<string, number> = {}
    for (let i = 0; i < 262_144; i++) vocab[`t${i}`] = i
    // Forward entries used by the encode assertion (ids overlap tN ids, which
    // is irrelevant here — the reverse map just takes the last token per id).
    vocab['<unk>'] = 0
    vocab['</s>'] = 1
    vocab['<s>'] = 2
    vocab['▁'] = 4
    vocab['a'] = 5
    vocab['▁a'] = 10
    vocab['last-token'] = 262_143

    const tok = createTokenizer({
      model: { type: 'BPE', vocab, merges: ['▁ a'] },
      added_tokens: [],
    })

    // The highest id is addressable: the reverse map was sized from the whole
    // vocab, not a truncated spread.
    expect(tok.decode([262_143])).toBe('last-token')
    expect(tok.encode('a')).toEqual([10])
    expect(tok.eosId).toBe(1)
    expect(tok.bosId).toBe(2)
  })

  test('applies merges stored as [left, right] pairs (Gemma 3 form)', () => {
    // Gemma 3's tokenizer.json serializes `model.merges` as two-element arrays
    // instead of the space-joined "a b" strings Phi-3/Qwen use. Keying a Map
    // on those arrays matches no lookup at all: every word silently falls
    // back to unmerged symbols, so encode still returns plausible ids and
    // nothing throws. (HF reference for a real gemma-3-1b prompt matches only
    // once this is handled.)
    const merges: Array<[string, string]> = [['▁', 'a'], ['a', 'b'], ['▁a', 'b']]
    const tok = createTokenizer({
      model: {
        type: 'BPE',
        vocab: { '▁': 0, a: 1, b: 2, ab: 3, '▁a': 4, '▁ab': 5 },
        merges,
      },
      added_tokens: [],
    })
    // ▁a then ▁ab, in merge-rank order: expected id 5 ('▁ab').
    expect(tok.encode('ab')).toEqual([5])
  })
})
