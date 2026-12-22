/**
 * UNIT TESTS â€” chunk-GEMM autotune probe selection (pickChunkTuneProbe in
 * engine-core.ts).
 *
 * The boot-time autotune used to time the MoE probe against
 * `weights.layers[0].moe.gateWeights` at N = spec.cAttnDim:
 *   - on a hybrid MoE (Qwen3.6) layer 0 is a GDN layer, not an attention one;
 *   - with the expert pool that tensor is a 9-slot slab, whose row count
 *     (9 x ffn = 4608 on Qwen3.6) is HALF the cAttn rows it was asked to
 *     compute (9216) â€” the kernel read past the storage buffer (clamped to
 *     zero by WebGPU robustness) and ranked candidates on a shape that never
 *     ships.
 * The probe must instead pick a dense projection weight buffer that actually
 * has the rows it claims, or skip tuning (the static ladder stays).
 */

import { describe, expect, test } from 'vitest'
import { pickChunkTuneProbe, type TuneProbeLayer } from '../../src/zero-tvm/engine-core.js'
type FakeBuf = { size: number }
type Layer = TuneProbeLayer<FakeBuf>
import { QWEN36_35B_A3B, QWEN3_8_27B_4BIT, QWEN35_4B } from '../../src/compiler/model-spec.js'

/** A fake GPUBuffer: the helper only ever reads `.size`. */
const buf = (size: number): FakeBuf => ({ size })

const rowBytes = (d: number, bits: number): number => (d * bits) / 8
const scaleRowBytes = (d: number): number => (d / 64) * 2

describe('pickChunkTuneProbe â€” MoE (Qwen3.6)', () => {
  const spec = QWEN36_35B_A3B
  const n = spec.cAttnDim
  const wRow = rowBytes(spec.d, spec.weightBits ?? 4)
  const sRow = scaleRowBytes(spec.d)

  const attnLayer = (scale = 1, biases = true): Layer => ({
    qkvWeights: buf(Math.ceil(scale * n * wRow)),
    qkvScales: buf(Math.ceil(scale * n * sRow)),
    ...(biases ? { qkvBiases: buf(Math.ceil(scale * n * sRow)) } : {}),
  })

  test('skips the GDN layer 0 gate stack and probes an attention projection with cAttnDim rows', () => {
    // layer 0: hybrid GDN + pooled expert slab - the old selection.
    const pooledGateWeights = buf(9 * spec.ffn * rowBytes(spec.d, spec.moe?.bits ?? 4))
    expect(pooledGateWeights.size).toBeLessThan(n * wRow) // the old probe shape did not fit
    const layer0: Layer = { ffnWeights: undefined, ffnScales: undefined, ffnBiases: undefined }
    const layers: Layer[] = [layer0, layer0, layer0, attnLayer()]

    const probe = pickChunkTuneProbe(layers, spec)
    expect(probe).not.toBeNull()
    expect(probe!.n).toBe(n)
    expect(probe!.weights).toBe(layers[3].qkvWeights)
    expect(probe!.scales).toBe(layers[3].qkvScales)
    expect(probe!.biases).toBe(layers[3].qkvBiases)
  })

  test('skips an attention layer whose qkv buffer is too small and uses a later valid one', () => {
    const short = attnLayer(0.5)
    const valid = attnLayer()
    const layers: Layer[] = [short, valid]
    const probe = pickChunkTuneProbe(layers, spec)
    expect(probe).not.toBeNull()
    expect(probe!.weights).toBe(valid.qkvWeights)
  })

  test('returns null (no tuning) when no layer has a fitting dense projection', () => {
    const layers: Layer[] = [{}, { qkvWeights: buf(n * wRow), qkvScales: buf(10) }]
    expect(pickChunkTuneProbe(layers, spec)).toBeNull()
  })

  test('MLX affine requires a fitting qkvBiases buffer', () => {
    expect(spec.weightFormat).toBe('mlx-safetensors')
    const noBias = attnLayer(1, false)
    expect(pickChunkTuneProbe([noBias], spec)).toBeNull()
    const smallBias: Layer = { ...attnLayer(1, false), qkvBiases: buf(n * sRow - 1) }
    expect(pickChunkTuneProbe([smallBias], spec)).toBeNull()
  })
})

describe('pickChunkTuneProbe â€” dense', () => {
  test('MLX dense probes gateUp (2 * ffn rows) from layer 0 ffn buffers', () => {
    const spec = QWEN3_8_27B_4BIT
    const n = 2 * spec.ffn
    const wRow = rowBytes(spec.d, spec.weightBits ?? 4)
    const sRow = scaleRowBytes(spec.d)
    const layer: Layer = {
      ffnWeights: buf(n * wRow),
      ffnScales: buf(n * sRow),
      ffnBiases: buf(n * sRow),
    }
    const probe = pickChunkTuneProbe([layer], spec)
    expect(probe).toMatchObject({ n })
    expect(probe!.weights).toBe(layer.ffnWeights)
    expect(probe!.biases).toBe(layer.ffnBiases)
  })

  test('MLC symmetric needs no biases (Qwen3.5)', () => {
    const spec = QWEN35_4B
    const n = 2 * spec.ffn
    const bits = spec.weightBits ?? 4
    const layer: Layer = {
      ffnWeights: buf(n * rowBytes(spec.d, bits)),
      ffnScales: buf(n * scaleRowBytes(spec.d)),
    }
    const probe = pickChunkTuneProbe([layer], spec)
    expect(probe).toMatchObject({ n })
    expect(probe!.biases).toBeNull()
  })

  test('dense returns null when layer 0 ffn buffers are missing or too small', () => {
    const spec = QWEN3_8_27B_4BIT
    expect(pickChunkTuneProbe([{}], spec)).toBeNull()
    expect(pickChunkTuneProbe([{
      ffnWeights: buf(16),
      ffnScales: buf(16),
      ffnBiases: buf(16),
    }], spec)).toBeNull()
  })
})
