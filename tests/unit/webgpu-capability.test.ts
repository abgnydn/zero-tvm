// THE LANDING'S DEVICE-FIT CHECK MUST MATCH WHAT THE ENGINE ACTUALLY REQUIRES.
//
// bootEngine requests 'shader-f16' as a REQUIRED device feature. An adapter
// that exists but lacks it cannot boot any model here — classifying it as
// "ready" would tell a visitor WebGPU is fine and enable a download that fails
// immediately. These pin the classification and the copy that names the real
// blocker (no adapter vs missing feature vs no WebGPU API at all).
import { describe, expect, it } from 'vitest'
import {
  classifyAdapter,
  isWebGpuBlocked,
  webgpuGuidance,
  webgpuBlockedLabel,
} from '../../src/landing.js'

const adapterWith = (features: string[]) => ({
  features: { has: (f: string) => features.includes(f) },
})

describe('WebGPU capability classification', () => {
  it('a missing adapter is blocked, never ready', () => {
    expect(classifyAdapter(null)).toBe('no-adapter')
    expect(classifyAdapter(undefined)).toBe('no-adapter')
    expect(isWebGpuBlocked(classifyAdapter(null))).toBe(true)
  })

  it('an adapter without shader-f16 is its own blocked state, not ready', () => {
    expect(classifyAdapter(adapterWith([]))).toBe('no-f16')
    expect(classifyAdapter(adapterWith(['subgroups']))).toBe('no-f16')
    expect(isWebGpuBlocked('no-f16')).toBe(true)
  })

  it('an adapter advertising shader-f16 is ready', () => {
    expect(classifyAdapter(adapterWith(['shader-f16']))).toBe('ready')
    expect(isWebGpuBlocked('ready')).toBe(false)
    // Optional features do not change the verdict.
    expect(classifyAdapter(adapterWith(['shader-f16', 'timestamp-query']))).toBe('ready')
  })

  it('an adapter whose features cannot be inspected is not accused of a deficit', () => {
    expect(classifyAdapter({})).toBe('ready')
  })

  it('each blocked state names its own cause and CTA label', () => {
    expect(webgpuGuidance('no-api')).toMatch(/WebGPU was not detected/i)
    expect(webgpuGuidance('no-adapter')).toMatch(/No WebGPU adapter/i)
    expect(webgpuGuidance('no-f16')).toMatch(/shader-f16/)
    expect(webgpuGuidance('unknown')).toBe('')
    expect(webgpuBlockedLabel('no-f16')).toBe('shader-f16 missing')
    expect(webgpuBlockedLabel('no-adapter')).toBe('WebGPU unavailable')
    expect(webgpuBlockedLabel('no-api')).toBe('WebGPU unavailable')
  })
})
