/**
 * Incremental token→text for hosts that stream deltas (agent-host,
 * agent-native).
 *
 * `tokenizer.decode([id])` per token is NOT a token's contribution to the
 * reply:
 *
 *   - the SentencePiece decoder (tokenizer.ts) strips one leading space from
 *     the sequence it is given — Phi-3's normalizer prepends ▁ and the strip
 *     removes it from the whole reply. Decoding `▁quick` alone returns
 *     "quick", so a token-by-token Phi-3 stream reads "Thequickbrownfox…"
 *     with every word boundary lost;
 *   - a UTF-8 character split across byte-fallback tokens decodes to U+FFFD
 *     per token (Qwen3 '①' = [48312, 254] → "��"), because the decoder's byte
 *     buffer never spans the call.
 *
 * Decoding the whole prefix and emitting the stable delta fixes both. A
 * trailing U+FFFD is held back because the next token may complete the
 * multi-byte sequence it stands for; `flush()` releases it at end of stream.
 */

// Type-only import: token-stream.ts must stay free of weight-loader's
// module-scope GPUBufferUsage so the library entry can load it in Node.
import type { Tokenizer } from './tokenizer.js'

const REPLACEMENT = 0xFFFD

export interface TokenStreamDecoder {
  /** Feed one generated token id; returns newly stable text (may be ''). */
  push(id: number): string
  /** End of stream: release any held trailing replacement characters. */
  flush(): string
}

export function createTokenStreamDecoder(tokenizer: Pick<Tokenizer, 'decode'>): TokenStreamDecoder {
  const ids: number[] = []
  let emitted = ''

  const emit = (text: string): string => {
    if (!text.startsWith(emitted)) return ''
    const piece = text.slice(emitted.length)
    emitted = text
    return piece
  }

  return {
    push(id: number): string {
      ids.push(id)
      const full = tokenizer.decode(ids)
      // Hold back a trailing run of U+FFFD: it may be the incomplete part of a
      // character the next byte token finishes. Everything before it is final.
      let end = full.length
      while (end > 0 && full.charCodeAt(end - 1) === REPLACEMENT) end--
      return emit(full.slice(0, end))
    },
    flush(): string {
      return emit(tokenizer.decode(ids))
    },
  }
}
