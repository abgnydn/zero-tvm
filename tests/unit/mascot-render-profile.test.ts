// Mascot render profile — the phone perf guard: coarse-pointer devices get a
// lighter DPR/fps profile so the raymarched character cannot eat a phone's
// frame budget; fine pointers keep the original 2x / 60fps profile.
import { describe, expect, it } from 'vitest'
import { mascotRenderProfile } from '../../src/mascot.js'

describe('mascotRenderProfile', () => {
  it('keeps the desktop profile at DPR 2 / 60fps for fine pointers', () => {
    expect(mascotRenderProfile(false)).toEqual({ maxDpr: 2, maxFps: 60 })
  })

  it('caps coarse pointers (phones/tablets) at DPR 1.5 / 30fps', () => {
    const phone = mascotRenderProfile(true)
    expect(phone).toEqual({ maxDpr: 1.5, maxFps: 30 })
    // Teeth: the coarse profile must be strictly lighter than desktop on both axes.
    const desktop = mascotRenderProfile(false)
    expect(phone.maxDpr).toBeLessThan(desktop.maxDpr)
    expect(phone.maxFps).toBeLessThan(desktop.maxFps)
  })
})
