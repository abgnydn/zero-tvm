/**
 * add_norm/add3_norm tail safety for D not divisible by 256 (Gemma3 d=1152).
 * CPU reference simulation of the shader's tiled loop.
 */
import { describe, expect, it } from 'vitest'

function cpuAddNorm(A: number[], B: number[], gamma: number[], eps: number) {
  const D = A.length
  const residual = new Array<number>(D)
  let sumSq = 0
  for (let i = 0; i < D; i++) {
    const v = A[i] + B[i]
    residual[i] = v
    sumSq += v * v
  }
  const rmsInv = 1 / Math.sqrt(sumSq / D + eps)
  const out = residual.map((v, i) => v * rmsInv * gamma[i])
  return { out, residual, rmsInv }
}

function tiledAddNorm(D: number, itersExpr: (D: number) => number, guard: boolean) {
  // simulate 256 threads, each does iters
  const A = Array.from({ length: D }, (_, i) => ((i % 17) - 8) / 10)
  const B = Array.from({ length: D }, (_, i) => ((i % 13) - 6) / 10)
  const gamma = Array.from({ length: D }, (_, i) => 0.5 + (i % 7) / 10)
  const eps = 1e-6
  const ref = cpuAddNorm(A, B, gamma, eps)

  const residual = new Array<number>(D).fill(0)
  const localVals: number[][] = Array.from({ length: 256 }, () => new Array<number>(itersExpr(D)).fill(0))
  let sumSqParts = new Array<number>(256).fill(0)
  const iters = itersExpr(D)
  for (let tid = 0; tid < 256; tid++) {
    for (let i = 0; i < iters; i++) {
      const idx = tid + i * 256
      if (!guard || idx < D) {
        const v = A[idx] + B[idx]
        localVals[tid][i] = v
        residual[idx] = v
        sumSqParts[tid] += v * v
      }
    }
  }
  const sumSq = sumSqParts.reduce((a, b) => a + b, 0)
  const rmsInv = 1 / Math.sqrt(sumSq / D + eps)
  const out = new Array<number>(D).fill(0)
  for (let tid = 0; tid < 256; tid++) {
    for (let i = 0; i < iters; i++) {
      const idx = tid + i * 256
      if (!guard || idx < D) out[idx] = localVals[tid][i] * rmsInv * gamma[idx]
    }
  }
  return { out, residual, ref }
}

describe('add_norm tail safety', () => {
  it('old D/256 loop misses tail for D=1152 (red)', () => {
    const { out, ref } = tiledAddNorm(1152, (D) => Math.floor(D / 256), false)
    // 128 elements (1152-1024) are never written
    let missed = 0
    for (let i = 1024; i < 1152; i++) if (out[i] === 0 && ref.out[i] !== 0) missed++
    expect(missed).toBeGreaterThan(0)
  })

  it('ceil(D/256)+guard is exact for D=1152', () => {
    const { out, residual, ref } = tiledAddNorm(1152, (D) => Math.ceil(D / 256), true)
    for (let i = 0; i < 1152; i++) {
      expect(Math.abs(out[i] - ref.out[i])).toBeLessThan(1e-6)
      expect(Math.abs(residual[i] - ref.residual[i])).toBeLessThan(1e-6)
    }
  })

  it('ceil(D/256)+guard keeps %256 case identical (D=3072)', () => {
    const { out, residual, ref } = tiledAddNorm(3072, (D) => Math.ceil(D / 256), true)
    for (let i = 0; i < 3072; i++) {
      expect(Math.abs(out[i] - ref.out[i])).toBeLessThan(1e-6)
      expect(Math.abs(residual[i] - ref.residual[i])).toBeLessThan(1e-6)
    }
  })
})

describe('d workgroup dispatch count', () => {
  it('uses ceil for non-%256 d (embedding grid)', () => {
    const WG = 256
    const d = 1152
    expect(Math.ceil(d / WG)).toBe(5)
    expect(d / WG).toBe(4.5) // old exact division truncates via u32 in host uniform
    expect(Math.ceil(3072 / WG)).toBe(12)
  })
})
