// QWEN4 CHAT TEMPLATE — our builder against the vendor's own jinja.
//
// Ground truth: chat_template.jinja from Qwen/Qwen4-35B-A3B
// (tokenizer-compat/chat_template.jinja) and
// mlx-community/Qwen4-35B-A3B-4bit/chat_template.jinja — byte-identical,
// sha256 33d8fe1cbc49b332…, fetched 2026-12-29. Every expected string below
// was rendered from that template through jinja2 3.1.6
// (ImmutableSandboxedEnvironment, add_generation_prompt=True, with the
// transformers-only `generation` mask tags stripped — they emit no text).
// None of these strings came out of the code under test.
//
// Shape for the engine's non-thinking chat path (enable_thinking=false →
// effort 'off'):
//
//   <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n
//   <|im_start|>user\n{content}<|im_end|>\n
//   <|im_start|>assistant\n{empty think block}{trimmed content}<|im_end|>\n
//   <|im_start|>assistant\n{empty think block}     ← generation prompt
//
// Things the template hides:
//   - it ALWAYS synthesizes the first system turn naming the reasoning
//     effort; a caller system message becomes a SECOND system turn.
//   - system/user content is NOT trimmed; assistant content is |trim'ed.
//   - with no reasoning_content/reasoning field supplied (our messages carry
//     none), every history assistant turn renders an empty think block —
//     for effort!='off' the closing tag comes from think_completion, for
//     'off' it is the template's explicit branch. Both yield the same text.
//   - the generation prompt is `<|im_start|>assistant\n` + the opening think
//     tag, and only effort 'off' appends the closing tag.
//
// NOT ported (the engine's ChatMessage has no such fields): the tools
// variable's definitions block, media content arrays, reasoning_content /
// reasoning fields, and the developer role (the template folds it to system).
//
// The tokenizer is a stub that returns the string it was handed — what is
// under test is the ASSEMBLY. (The dispatch in model-select.ts cannot be
// reached from a unit test: it imports tokenizer.ts → weight-loader.ts, which
// reads GPUBufferUsage at module scope.)

import { describe, expect, it } from 'vitest'
import { buildQwen4ChatPrompt, type Qwen4Effort } from '../../src/zero-tvm/tokenizer-bpe.ts'

type Msg = { role: 'system' | 'user' | 'assistant'; content: string }

/** Hands back the text instead of ids, so the assertion reads as the prompt. */
const capture = { encode: (t: string) => [t] as unknown as number[] }
const qwen4 = (msgs: Msg[], effort: Qwen4Effort = 'off') =>
  buildQwen4ChatPrompt(msgs, capture, { effort }) as unknown as string[]

// Assembled from fragments so the source never embeds the literal markup.
const OPEN = '<' + 'think' + '>'
const CLOSE = '<' + '/think' + '>'
const SYS = (effort: Qwen4Effort) =>
  `<|im_start|>system\nReasoning effort is set to ${effort}.<|im_end|>\n`
const HEAD = '<|im_start|>assistant\n'

describe('qwen4 chat template', () => {
  it('synthesizes the effort system turn and closes an empty think block when effort is off', () => {
    expect(qwen4([{ role: 'user', content: 'Hi' }]).join('')).toBe(
      SYS('off')
      + '<|im_start|>user\nHi<|im_end|>\n'
      + HEAD + OPEN + CLOSE,
    )
  })

  it('leaves the generation think tag open when the default effort is high', () => {
    // Vendor default: no enable_thinking/reasoning_effort → effort 'high',
    // generation prompt ends at the opening tag so the model thinks first.
    expect(buildQwen4ChatPrompt([{ role: 'user', content: 'Hi' }], capture) as unknown as string[])
      .toEqual([
        SYS('high') + '<|im_start|>user\nHi<|im_end|>\n',
        HEAD + OPEN,
      ])
  })

  it('names whichever effort was selected in the synthesized system turn', () => {
    for (const effort of ['low', 'xhigh'] as const) {
      expect(qwen4([{ role: 'user', content: 'Hi' }], effort).join(''))
        .toBe(SYS(effort) + '<|im_start|>user\nHi<|im_end|>\n' + HEAD + OPEN)
    }
  })

  it('keeps a caller system message as a SECOND system turn, untrimmed', () => {
    expect(qwen4([
      { role: 'system', content: '  be brief  ' },
      { role: 'user', content: '  Hi  ' },
    ]).join('')).toBe(
      SYS('off')
      + '<|im_start|>system\n  be brief  <|im_end|>\n'
      + '<|im_start|>user\n  Hi  <|im_end|>\n'
      + HEAD + OPEN + CLOSE,
    )
  })

  it('trims assistant content but not user content across turns', () => {
    expect(qwen4([
      { role: 'user', content: '  padded  ' },
      { role: 'assistant', content: '  reply  ' },
      { role: 'user', content: 'next' },
    ]).join('')).toBe(
      SYS('off')
      + '<|im_start|>user\n  padded  <|im_end|>\n'
      + HEAD + OPEN + CLOSE + 'reply<|im_end|>\n'
      + '<|im_start|>user\nnext<|im_end|>\n'
      + HEAD + OPEN + CLOSE,
    )
  })

  it('renders history assistant turns the same under effort high and off', () => {
    const msgs: Msg[] = [
      { role: 'user', content: 'first' },
      { role: 'assistant', content: '  one  ' },
      { role: 'user', content: 'second' },
    ]
    expect(qwen4(msgs, 'high').join('')).toBe(
      SYS('high')
      + '<|im_start|>user\nfirst<|im_end|>\n'
      + HEAD + OPEN + CLOSE + 'one<|im_end|>\n'
      + '<|im_start|>user\nsecond<|im_end|>\n'
      + HEAD + OPEN,
    )
    expect(qwen4(msgs, 'off').join('')).toBe(
      SYS('off')
      + '<|im_start|>user\nfirst<|im_end|>\n'
      + HEAD + OPEN + CLOSE + 'one<|im_end|>\n'
      + '<|im_start|>user\nsecond<|im_end|>\n'
      + HEAD + OPEN + CLOSE,
    )
  })

  it('allows an empty assistant turn (trimmed to empty)', () => {
    expect(qwen4([
      { role: 'user', content: 'Hi' },
      { role: 'assistant', content: '   ' },
      { role: 'user', content: 'again' },
    ]).join('')).toBe(
      SYS('off')
      + '<|im_start|>user\nHi<|im_end|>\n'
      + HEAD + OPEN + CLOSE + '<|im_end|>\n'
      + '<|im_start|>user\nagain<|im_end|>\n'
      + HEAD + OPEN + CLOSE,
    )
  })

  it('encodes history and the generation prompt separately and reports genStart', () => {
    const split = { genStart: 0 }
    const out = buildQwen4ChatPrompt([{ role: 'user', content: 'Hi' }], capture, { effort: 'off', split }) as unknown as string[]
    expect(split.genStart).toBe(1)
    expect(out).toEqual([
      SYS('off') + '<|im_start|>user\nHi<|im_end|>\n',
      HEAD + OPEN + CLOSE,
    ])
  })
})

// -------------------------------------------------- prefix stability
//
// tokenizer-bpe.ts:446 claims a re-rendered ChatML transcript makes each turn
// an exact extension of the previous one, and the engine's cross-turn KV reuse
// (engine-core.ts computeReuseStart) is built on it. A template that re-renders
// past turns differently destroys that reuse silently, so every template added
// here is checked for it. Qwen4 is hybrid (3 of 4 layers linear), so a future
// spec needs this for the GDN rewind snapshot too.

describe('prefix stability', () => {
  it('is append-only across turns for effort off and high', () => {
    const chat: Msg[] = [
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'one' },
      { role: 'user', content: 'second' },
      { role: 'assistant', content: 'two' },
      { role: 'user', content: 'third' },
      { role: 'assistant', content: 'three' },
    ]
    for (const effort of ['off', 'high'] as const) {
      const prompts: string[] = []
      for (let i = 0; i < chat.length; i++) if (chat[i].role === 'assistant') prompts.push(qwen4(chat.slice(0, i), effort).join(''))
      expect(prompts.length).toBe(3)
      for (let k = 1; k < prompts.length; k++) expect(prompts[k].startsWith(prompts[k - 1])).toBe(true)
    }
  })
})
