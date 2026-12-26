// The chat-page model switcher must only offer models that can actually chat
// on that page. Pending/embedding-only/decision-only specs must be excluded;
// the filter is exported so this stays a pure unit test (no DOM/WebGPU).

import { describe, expect, it } from 'vitest'
import { SHIPPED_MODELS, modelBranding } from '../../src/zero-tvm/model-registry.ts'
import { isChatSwitchable } from '../../src/zero-tvm/model-switcher.ts'

describe('model switcher filter (chat surface)', () => {
  it('excludes decision-only and embedding-only specs', () => {
    for (const { param, spec } of SHIPPED_MODELS) {
      if (spec.decisionOnly) {
        expect(isChatSwitchable(spec), `decision-only must not be chat-switchable: ${param}`).toBe(false)
      }
      if (spec.embeddingOnly) {
        expect(isChatSwitchable(spec), `embedding-only must not be chat-switchable: ${param}`).toBe(false)
      }
    }
  })

  it('excludes pending specs and includes validated chat specs', () => {
    const switchable = SHIPPED_MODELS.filter(({ spec }) => isChatSwitchable(spec))
    expect(switchable.length).toBeGreaterThan(0)
    for (const { param, spec } of switchable) {
      const b = modelBranding(spec)
      expect(b.pending, `pending leaked into switcher: ${param}`).not.toBe(true)
      expect(spec.embeddingOnly, `embedding leaked into switcher: ${param}`).not.toBe(true)
      expect(spec.decisionOnly, `decision leaked into switcher: ${param}`).not.toBe(true)
    }
    // Known chat models stay available.
    const params = new Set(switchable.map((m) => m.param))
    for (const p of ['qwen36', 'qwen35', 'llama32', '']) {
      expect(params.has(p), `expected chat model in switcher: ${p || '(phi3)'}`).toBe(true)
    }
  })
})
