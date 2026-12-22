/**
 * UNIT TESTS — the ?sg=0 bisection flag must reach the chunk-GEMM ladder.
 *
 * variants.ts defines ?sg=0 as disabling every subgroup shader, and
 * parseVariantFlags turns it into named.subgroups=false, which reaches
 * compile(device, { subgroups }, spec). But compile() used to build the
 * matrix-unit pipelines (int4_matmul_sg_e1 / _e5) from
 * device.features alone, so ?sg=0 still ran E5/sgmat prefill. A bisection arm
 * that does not change the kernel it claims to disable voids every conclusion
 * drawn from it.
 *
 * compile() only calls createShaderModule / createComputePipeline / features,
 * so a fake device pins the pipeline matrix headlessly.
 */

import { describe, expect, it } from 'vitest'
import { compile } from '../../src/compiler/compiler.js'
import { PHI3 } from '../../src/compiler/model-spec.js'
import { parseVariantFlags } from '../../src/zero-tvm/variants.js'
import { pickChunkGemm } from '../../src/zero-tvm/engine-core.js'

const MATRIX_FEATURE = 'chromium-experimental-subgroup-matrix'

function fakeDevice(features: string[]): GPUDevice {
  return {
    features: new Set(features),
    createShaderModule: () => ({}),
    createComputePipeline: (desc: GPUComputePipelineDescriptor) => ({ label: desc.label }),
  } as unknown as GPUDevice
}

describe('the subgroups compile flag gates the matrix-unit pipelines', () => {
  const matrixFeatures = ['shader-f16', 'subgroups', MATRIX_FEATURE]

  it('default (subgroups: true) builds sgmat and E5 on a matrix-unit device', () => {
    const P = compile(fakeDevice(matrixFeatures), { subgroups: true }, PHI3).pipelines
    expect(P.int4MatmulSgMat).not.toBeNull()
    expect(P.int4MatmulSgMatAffine).not.toBeNull()
    expect(P.int4MatmulSgE5).not.toBeNull()
    expect(P.int4MatmulSgE5Affine).not.toBeNull()
  })

  it('subgroups: false leaves every matrix-unit pipeline null on the same device', () => {
    const P = compile(fakeDevice(matrixFeatures), { subgroups: false }, PHI3).pipelines
    expect(P.int4MatmulSgMat).toBeNull()
    expect(P.int4MatmulSgMatAffine).toBeNull()
    expect(P.int4MatmulSgE5).toBeNull()
    expect(P.int4MatmulSgE5Affine).toBeNull()
    // The scalar/vec4 subgroup family follows the same flag already.
    expect(P.int4MatmulSg).toBeNull()
    expect(P.int4MatmulBatchedDyn).toBeNull()
  })

  it('no matrix feature means no matrix-unit pipelines even with subgroups: true', () => {
    const P = compile(fakeDevice(['shader-f16', 'subgroups']), { subgroups: true }, PHI3).pipelines
    expect(P.int4MatmulSgMat).toBeNull()
    expect(P.int4MatmulSgE5).toBeNull()
  })

  it('the ?sg=0 flag chain ends at matvec when no matrix pipeline exists', () => {
    const flags = parseVariantFlags('?sg=0', { hasSubgroupsFeature: true, sgSizeOk: true })
    expect(flags.subgroups).toBe(false)
    const P = compile(fakeDevice(matrixFeatures), { subgroups: flags.subgroups }, PHI3).pipelines
    const pick = pickChunkGemm({
      chunkTiled: false,
      dimsOK: true,
      capTiles64: true,
      e5Ready: P.int4MatmulSgE5 != null,
      sgmatReady: P.int4MatmulSgMat != null,
      cap: 64, // no matrix unit -> resolveChunkCap's fallback
    })
    expect(pick.used).toBe('matvec')
    expect(pick.rejected).toBeNull()
  })
})
