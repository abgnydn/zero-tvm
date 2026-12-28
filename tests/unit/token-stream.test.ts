// STREAMED TOKEN DECODING — the agent hosts' delta decoder.
//
// Both agent hosts used to turn each generated token into text with
// `tokenizer.decode([id])`. That is not a token's contribution to the reply:
//
//   - the SentencePiece decoder (tokenizer.ts) strips one leading space from
//     the sequence it is given (Phi-3's normalizer prepends ▁ and the decoder
//     removes it from the whole reply). Decoding mid-sentence token 4996
//     (`▁quick`) alone returns "quick", so a token-by-token Phi-3 stream reads
//     "Thequickbrownfoxjumpsoverthelazydog." — every word boundary lost.
//   - a UTF-8 character split across byte-fallback tokens decodes to U+FFFD
//     per token: in the Qwen3 fixture '①' is tokens [48312, 254] → "��" one
//     token at a time, and ZWJ emoji lose their joiners.
//
// createTokenStreamDecoder decodes the whole prefix and emits the stable
// delta; it holds a trailing U+FFFD until the next token can complete it.

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, test, vi } from 'vitest'

vi.mock('../../src/zero-tvm/weight-loader.js', () => ({ PHI3_MODEL_BASE: 'https://example.invalid/' }))

const { createTokenizer } = await import('../../src/zero-tvm/tokenizer.js')
const { createByteLevelTokenizer } = await import('../../src/zero-tvm/tokenizer-bpe.js')
const { createTokenStreamDecoder } = await import('../../src/zero-tvm/token-stream.js')

const HERE = import.meta.dirname
const readJson = (name: string) => JSON.parse(readFileSync(join(HERE, '..', 'tokenizer', name), 'utf8'))
const phi = createTokenizer(readJson('tokenizer.json'))
const qwen = createByteLevelTokenizer(readJson('tokenizer-qwen3.json'))

function streamAll(tok: { decode(ids: number[] | Int32Array): string }, ids: number[]): string[] {
  const d = createTokenStreamDecoder(tok)
  const pieces = ids.map((id) => d.push(id))
  pieces.push(d.flush())
  return pieces
}

describe('createTokenStreamDecoder', () => {
  test('preserves every word boundary for an SPM (Phi-3) stream', () => {
    const text = 'The quick brown fox jumps over the lazy dog.'
    const ids = phi.encode(text)
    expect(phi.decode(ids)).toBe(text)

    // The old per-token decode (decode([id]) joined) produces
    // "Thequickbrownfoxjumpsoverthelazydog." — no spaces at all.
    const pieces = streamAll(phi, ids)
    expect(pieces.join('')).toBe(text)

    const d = createTokenStreamDecoder(phi)
    expect(d.push(ids[0])).toBe('The')
    expect(d.push(ids[1])).toBe(' quick')
  })

  test('holds a split UTF-8 character until its byte tokens complete (Qwen3)', () => {
    const ids = qwen.encode('①')
    expect(ids.length).toBeGreaterThan(1)
    expect(qwen.decode(ids)).toBe('①')

    const d = createTokenStreamDecoder(qwen)
    const pieces = ids.map((id) => d.push(id))
    // Nothing unstable leaks before the character is complete.
    for (const p of pieces.slice(0, -1)) expect(p).toBe('')
    expect(pieces.join('')).toBe('①')
    expect(d.flush()).toBe('')
  })

  test('keeps a ZWJ emoji whole across tokens', () => {
    const emoji = '👩🏽‍🔬'
    const ids = qwen.encode(emoji)
    expect(ids.length).toBeGreaterThan(2)
    const pieces = streamAll(qwen, ids)
    expect(pieces.join('')).toBe(emoji)
    expect(pieces.join('')).not.toContain('\uFFFD')
  })

  test('flush releases a trailing replacement character that never completed', () => {
    // Token 1 is ordinary text; token 2 can only ever decode to U+FFFD.
    // It is held while more tokens might arrive, then released at end of stream.
    const stub = { decode: (ids: number[]) => ids.map((id) => (id === 1 ? 'x' : '\uFFFD')).join('') }
    const d = createTokenStreamDecoder(stub)
    expect(d.push(1)).toBe('x')
    expect(d.push(2)).toBe('')
    expect(d.flush()).toBe('\uFFFD')
  })
})
