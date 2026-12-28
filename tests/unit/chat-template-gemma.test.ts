// GEMMA 3 CHAT TEMPLATE — our builder against the vendor's own jinja.
//
// Ground truth: the chat_template in
// mlx-community/gemma-3-1b-it-4bit tokenizer_config.json (fetched 2026-12-28
// from huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/main/tokenizer_config.json).
// Every expected string below was rendered from that vendor template through
// jinja2 3.1.6 (ImmutableSandboxedEnvironment with bos_token '<bos>' and
// add_generation_prompt True) — none of these strings came out of the code
// under test.
//
// The template's shape, with the parts that are easy to get wrong:
//
//   {{ bos_token }}
//   {%- if messages[0]['role'] == 'system' -%}
//       ... first_user_prefix = messages[0]['content'] + '\n\n'
//       ... loop_messages = messages[1:]
//   {%- else -%}
//       first_user_prefix = "" ; loop_messages = messages
//   {%- endif -%}
//   {%- for message in loop_messages -%}
//       ... raise_exception unless user/assistant alternate
//       {%- if message['role'] == 'assistant' -%}{%- set role = "model" -%}
//       {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}
//       {{ message['content'] | trim }}
//       {{ '<end_of_turn>\n' }}
//   {%- endfor -%}
//   {%- if add_generation_prompt -%}{{'<start_of_turn>model\n'}}{%- endif -%}
//
// Jinja `{%-` / `-%}` strip template-source whitespace only, so the rendered
// transcript is the concatenation of the quoted string literals with no extra
// newlines: `<bos>` with no newline before the first role header.
//
// NOT ported: the alternation guard (chat history always alternates) and the
// image/list content branch (our ChatMessage.content is a string). A system
// message that is NOT first is rendered as its own `system` turn, which is
// what the template's non-raising branch does.
//
// The tokenizer is a stub that returns the string it was handed — what is
// under test is the ASSEMBLY. (The dispatch in model-select.ts cannot be
// reached from a unit test: it imports tokenizer.ts → weight-loader.ts, which
// reads GPUBufferUsage at module scope.)

import { describe, expect, it } from 'vitest'
import { buildGemmaChatPrompt } from '../../src/zero-tvm/tokenizer-bpe.ts'

type Msg = { role: 'system' | 'user' | 'assistant'; content: string }

/** Hands back the text instead of ids, so the assertion reads as the prompt. */
const capture = { encode: (t: string) => [t] as unknown as number[] }
const gemma = (msgs: Msg[]) => buildGemmaChatPrompt(msgs, capture) as unknown as string[]

describe('gemma chat template', () => {
  it('renders a single user turn plus the model generation prompt', () => {
    expect(gemma([{ role: 'user', content: 'Hi' }])[0])
      .toBe('<bos><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n')
  })

  it('labels the assistant role "model" and trims user and assistant content', () => {
    expect(gemma([
      { role: 'user', content: 'Hi' },
      { role: 'assistant', content: '  Hello!  ' },
      { role: 'user', content: '  padded  ' },
    ])[0]).toBe(
      '<bos>'
      + '<start_of_turn>user\nHi<end_of_turn>\n'
      + '<start_of_turn>model\nHello!<end_of_turn>\n'
      + '<start_of_turn>user\npadded<end_of_turn>\n'
      + '<start_of_turn>model\n',
    )
  })

  it('folds a leading system message into the FIRST user turn with \\n\\n, untrimmed', () => {
    // The template does NOT |trim the system content; only message content is
    // trimmed. So the padding around "be brief" survives inside the prefix.
    expect(gemma([{ role: 'system', content: '  be brief  ' }, { role: 'user', content: '  Hi  ' }])[0])
      .toBe('<bos><start_of_turn>user\n  be brief  \n\nHi<end_of_turn>\n<start_of_turn>model\n')
  })

  it('folds the system message only into the first turn as the chat grows', () => {
    expect(gemma([
      { role: 'system', content: 'You are terse.' },
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'one' },
      { role: 'user', content: 'second' },
    ])[0]).toBe(
      '<bos><start_of_turn>user\nYou are terse.\n\nfirst<end_of_turn>\n'
      + '<start_of_turn>model\none<end_of_turn>\n'
      + '<start_of_turn>user\nsecond<end_of_turn>\n<start_of_turn>model\n',
    )
  })

  it('drops the system content when no user turn follows it', () => {
    // loop_messages = messages[1:] is empty, so first_user_prefix is never
    // emitted; only bos + the generation prompt remain.
    expect(gemma([{ role: 'system', content: 'You are terse.' }])[0])
      .toBe('<bos><start_of_turn>model\n')
  })

  it('trims ends but keeps inner newlines, and allows empty content', () => {
    expect(gemma([
      { role: 'user', content: '  line1\nline2  ' },
      { role: 'assistant', content: '\nreply\n' },
      { role: 'user', content: '  ' },
      { role: 'assistant', content: '' },
    ])[0]).toBe(
      '<bos>'
      + '<start_of_turn>user\nline1\nline2<end_of_turn>\n'
      + '<start_of_turn>model\nreply<end_of_turn>\n'
      + '<start_of_turn>user\n<end_of_turn>\n'
      + '<start_of_turn>model\n<end_of_turn>\n'
      + '<start_of_turn>model\n',
    )
  })

  it('takes bos as a parameter', () => {
    const out = buildGemmaChatPrompt([{ role: 'user', content: 'Hi' }], capture, { bosToken: '<|bos|>' }) as unknown as string[]
    expect(out[0]).toBe('<|bos|><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n')
  })
})

// -------------------------------------------------- prefix stability
//
// tokenizer-bpe.ts:446 claims a re-rendered ChatML transcript makes each turn
// an exact extension of the previous one, and the engine's cross-turn KV reuse
// (engine-core.ts computeReuseStart) is built on it. A template that re-renders
// past turns differently destroys that reuse silently, so every template added
// here is checked for it.
//
// This is the STRING-level property (the stub tokenizer is the identity). The
// Gemma template folds the system message into the FIRST turn and never moves
// it, so the property holds with a system message too — the case chat.ts
// actually sends.

describe('prefix stability', () => {
  it('is append-only across turns, with and without a system message', () => {
    const chat: Msg[] = [
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'one' },
      { role: 'user', content: 'second' },
      { role: 'assistant', content: 'two' },
      { role: 'user', content: 'third' },
      { role: 'assistant', content: 'three' },
    ]
    for (const msgs of [chat, [{ role: 'system', content: 'You are terse.' } as Msg, ...chat]]) {
      // The prompt the engine sends at each assistant turn: every message up to
      // — not including — that reply. Same construction as
      // scripts/prefix-stability-test.mjs.
      const prompts: string[] = []
      for (let i = 0; i < msgs.length; i++) if (msgs[i].role === 'assistant') prompts.push(gemma(msgs.slice(0, i))[0])
      expect(prompts.length).toBe(3)
      for (let k = 1; k < prompts.length; k++) expect(prompts[k].startsWith(prompts[k - 1])).toBe(true)
    }
  })
})
