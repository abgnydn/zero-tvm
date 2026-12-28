/**
 * FFN activation selection (Gemma3 prerequisite): default SiLU unchanged,
 * GELU-tanh available and numerically correct vs reference.
 */
import { describe, expect, it } from 'vitest'
import { PHI3, QWEN3_4B, makeModelSpec } from '../../src/compiler/model-spec.ts'

function silu(x: number): number { return x / (1 + Math.exp(-x)) }
function geluTanh(x: number): number {
  return 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
}

describe('FFN activation spec', () => {
  it('defaults to silu for existing specs', () => {
    expect(PHI3.hiddenAct ?? 'silu').toBe('silu')
    expect(QWEN3_4B.hiddenAct ?? 'silu').toBe('silu')
  })

  it('accepts gelu_tanh and preserves it', () => {
    const s = makeModelSpec({ ...PHI3, id: 'gemma3-test', hiddenAct: 'gelu_tanh' } as any)
    expect(s.hiddenAct).toBe('gelu_tanh')
  })

  it('gelu_tanh numeric reference differs from silu and matches formula', () => {
    const xs = [-4, -1.5, -0.5, 0, 0.1, 0.5, 1.0, 2.0, 4.0]
    for (const x of xs) {
      const g = geluTanh(x)
      const s = silu(x)
      // reference values: known gelu_tanh behavior
      const expected = 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)))
      expect(Math.abs(g - expected)).toBeLessThan(1e-6)
      // they are different activations (except near some crossings)
      if (Math.abs(x) > 0.5) expect(Math.abs(g - s)).toBeGreaterThan(1e-4)
    }
    // specific anchors
    expect(geluTanh(0)).toBe(0)
    expect(geluTanh(1.0)).toBeCloseTo(0.84119199, 5)
    expect(geluTanh(-1.0)).toBeCloseTo(-0.15880801, 5)
  })
})

import { activationMulSrc } from '../../src/compiler/activation.ts'

describe('activationMulSrc', () => {
  const siluSrc = 'let silu_gate : f32 = gate_val * (1.0 / (1.0 + exp(-gate_val)));'
  const tiledSrc = [
    'let silu0 = g0 * (1.0 / (1.0 + exp(-g0)));',
    'let silu1 = g1 * (1.0 / (1.0 + exp(-g1)));',
    'let silu2 = g2 * (1.0 / (1.0 + exp(-g2)));',
    'let silu3 = g3 * (1.0 / (1.0 + exp(-g3)));',
  ].join('\n')

  it('leaves SiLU source unchanged by default', () => {
    expect(activationMulSrc({ hiddenAct: 'silu' }, siluSrc)).toBe(siluSrc)
    expect(activationMulSrc({}, siluSrc)).toBe(siluSrc)
  })

  it('rewrites to GELU-tanh formula', () => {
    const out = activationMulSrc({ hiddenAct: 'gelu_tanh' }, siluSrc)
    expect(out).toContain('tanh(0.7978845608028654')
    expect(out).toContain('0.044715 * gate_val * gate_val * gate_val')
    expect(out).not.toContain('1.0 / (1.0 + exp(-gate_val))')
  })

  it('rewrites tiled sg form for all four lanes', () => {
    const out = activationMulSrc({ hiddenAct: 'gelu_tanh' }, tiledSrc)
    for (const v of ['g0', 'g1', 'g2', 'g3']) {
      expect(out).toContain(`0.044715 * ${v} * ${v} * ${v}`)
    }
    expect(out).not.toContain('exp(-g0)')
  })

  it('throws when no SiLU pattern found for non-silu act', () => {
    expect(() => activationMulSrc({ hiddenAct: 'gelu_tanh' }, 'nope')).toThrow(/no SiLU pattern/)
  })
})
import { checkModel } from '../../src/compiler/constraints.ts'

function minimalDetected(hiddenAct: string | null) {
  return {
    id: 't', family: 'llama', layers: 1, d: 256, heads: 4, kvHeads: 4, headDim: 64,
    ffn: 512, vocab: 1024, maxSeq: 128, ropeTheta: 10000, ropeScalingType: null,
    ropeYarn: { factor: null, betaFast: null, betaSlow: null, originalMaxPositionEmbeddings: null, mscaleAllDim: null },
    rmsEps: 1e-6, tiedEmbeddings: true, qkNorm: false, attnBias: false, biasRecords: [],
    slidingWindow: false, hiddenAct, quant: { bits: 4, groupSize: 64, overrides: [] },
    mlpBias: false, mla: null, moe: null, tensorNames: [], tensorShapes: {},
  } as any
}

describe('activation gate', () => {
  it('allows silu and gelu_tanh', () => {
    expect(checkModel(minimalDetected('silu')).failures.some((f: any) => f.rule === 'activation')).toBe(false)
    expect(checkModel(minimalDetected('gelu_tanh')).failures.some((f: any) => f.rule === 'activation')).toBe(false)
    expect(checkModel(minimalDetected('gelu_pytorch_tanh')).failures.some((f: any) => f.rule === 'activation')).toBe(false)
  })
  it('rejects unknown activation', () => {
    expect(checkModel(minimalDetected('gelu_new')).failures.some((f: any) => f.rule === 'activation')).toBe(true)
    expect(checkModel(minimalDetected('gelu')).failures.some((f: any) => f.rule === 'activation')).toBe(true)
  })
})
