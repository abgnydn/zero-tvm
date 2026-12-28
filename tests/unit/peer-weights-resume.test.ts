/**
 * PEER-WEIGHTS RESUME — a torn local file must be re-served and repaired.
 *
 * Red on `a2ef0ae`: the guest builds its resume set from NAMES ONLY
 * (`localFiles` discards sizes), the host filters by name, so a truncated
 * file is never re-served — `pullWeights` still resolves with `pull-done`
 * (a false success) while the file stays torn, and the MLC loader later
 * serves those OPFS bytes with no size validation.
 *
 * Three distinctions are pinned deliberately:
 *   A. torn (SHORT) size   — must be repaired (RED now: host sends no pieces,
 *                            the guest keeps its 10-byte file);
 *   B. complete file       — skipped and untouched (control; green before
 *                            and after the fix);
 *   C. same-length damage  — size-based repair CANNOT see it: sizes match,
 *                            the file stays skipped and stays wrong. The
 *                            per-piece SHA only validates pieces in transit,
 *                            never an existing local file (characterized
 *                            boundary, not a fix target);
 *   D. later loader validation — MLX validates `byteLength` and refetches
 *                            torn cache entries; the MLC Tier-1 OPFS tier
 *                            returns cached bytes unchecked (source pins —
 *                            update deliberately if a layer gains checks).
 *
 * Real `serveWeights` + real `pullWeights` over a fake loopback channel and
 * a fake OPFS (`navigator.storage` stub). No browser, no GPU, no weights.
 */

import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { serveWeights, pullWeights } from '../../src/zero-tvm/peer-weights.ts'
import { opfsDirFor } from '../../src/zero-tvm/model-registry.ts'
import type { ModelSpec } from '../../src/compiler/model-spec.js'

const HERE = dirname(fileURLToPath(import.meta.url))
const SRC = resolve(HERE, '../../src/zero-tvm')

const hostSpec = { id: 'host-model' } as ModelSpec
const guestSpec = { id: 'guest-model' } as ModelSpec

const bytes = (len: number, fill: (i: number) => number) =>
  Uint8Array.from({ length: len }, (_, i) => fill(i))

// ── fake OPFS ───────────────────────────────────────────────────────────────

type Files = Map<string, Uint8Array>

function fileHandleFor(files: Files, name: string) {
  return {
    kind: 'file' as const,
    async getFile() {
      const data = files.get(name)!
      return {
        size: data.byteLength,
        slice: (a: number, b?: number) => ({ arrayBuffer: async () => data.slice(a, b).buffer }),
      }
    },
    async createWritable() {
      let staged: Uint8Array | null = null
      return {
        write: async (d: unknown) => {
          staged = d instanceof Uint8Array ? d.slice() : new Uint8Array(d as ArrayBuffer)
        },
        close: async () => { if (staged) files.set(name, staged) },
      }
    },
  }
}

function dirHandleFor(files: Files) {
  return {
    kind: 'directory' as const,
    async getFileHandle(name: string, opts?: { create?: boolean }) {
      if (!files.has(name)) {
        if (!opts?.create) throw new Error(`NotFoundError: ${name}`)
        files.set(name, new Uint8Array(0))
      }
      return fileHandleFor(files, name)
    },
    async *[Symbol.asyncIterator]() {
      for (const [name] of files) {
        yield [name, { kind: 'file', getFile: async () => ({ size: files.get(name)!.byteLength }) }]
      }
    },
  }
}

function makeRoot(dirs: Record<string, Files>) {
  return {
    async getDirectoryHandle(name: string, opts?: { create?: boolean }) {
      const existing = dirs[name]
      if (existing) return dirHandleFor(existing)
      if (!opts?.create) throw new Error(`NotFoundError: ${name}`)
      dirs[name] = new Map()
      return dirHandleFor(dirs[name])
    },
  }
}

// ── fake loopback RTCDataChannel pair ───────────────────────────────────────

function channelPair() {
  const make = () => {
    const listeners = new Map<string, Array<(e: any) => void>>()
    const ep: any = {
      readyState: 'open',
      binaryType: '',
      bufferedAmount: 0,
      bufferedAmountLowThreshold: 0,
      binarySends: 0,
      pullMsg: null as null | { type: string; have: unknown[] },
      peer: undefined as any,
      listeners,
      addEventListener(type: string, fn: (e: any) => void) {
        const list = listeners.get(type) ?? []
        list.push(fn)
        listeners.set(type, list)
      },
      removeEventListener(type: string, fn: (e: any) => void) {
        listeners.set(type, (listeners.get(type) ?? []).filter((f) => f !== fn))
      },
      send(data: string | ArrayBuffer) {
        if (typeof data !== 'string') ep.binarySends++
        else {
          try {
            const msg = JSON.parse(data)
            if (msg.type === 'pull') ep.pullMsg = msg
          } catch { /* control JSON we do not inspect */ }
        }
        const target = ep.peer
        // Ordered delivery, exactly like the real channel.
        queueMicrotask(() => {
          for (const fn of [...(target.listeners.get('message') ?? [])]) fn({ data })
        })
      },
    }
    return ep
  }
  const host = make()
  const guest = make()
  host.peer = guest
  guest.peer = host
  return { host, guest }
}

// ── tests ───────────────────────────────────────────────────────────────────

const HOST_BYTES = bytes(1000, (i) => (i * 7 + 3) % 256)
const TORN_BYTES = bytes(10, (i) => (i * 7 + 3) % 256) // the same prefix, short
const DAMAGED_BYTES = bytes(1000, (i) => 255 - ((i * 11 + 5) % 256)) // right size, wrong content

function setup(guestFile: Uint8Array, hostFile: Uint8Array) {
  const guestFiles: Files = new Map([['shard.bin', guestFile]])
  const hostFiles: Files = new Map([['shard.bin', hostFile]])
  const root = makeRoot({
    [opfsDirFor(hostSpec)]: hostFiles,
    [opfsDirFor(guestSpec)]: guestFiles,
  })
  vi.stubGlobal('navigator', { storage: { getDirectory: async () => root } })
  const pair = channelPair()
  return { ...pair, guestFiles }
}

describe('peer-weights resume of a torn local file', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('A1: pull-done is a false success while the torn file stays short', async () => {
    const { host, guest, guestFiles } = setup(TORN_BYTES, HOST_BYTES)
    serveWeights(host, hostSpec)
    const result = await pullWeights(guest, guestSpec)
    // pullWeights resolves with pull-done — today it resolves while the local
    // file is still torn: the false success this test exists to catch.
    expect(result.files, 'repaired file counted once (not pre-count + re-count)').toBe(1)
    expect(result.bytes, 'only the transferred bytes are counted').toBe(1000)
    const local = guestFiles.get('shard.bin')!
    expect(local.byteLength, 'the torn local file must be repaired').toBe(1000)
    expect(local, 'the repaired bytes are the host’s').toEqual(HOST_BYTES)
  })

  it('A2: the host re-serves the torn file (mechanism)', async () => {
    const { host, guest } = setup(TORN_BYTES, HOST_BYTES)
    serveWeights(host, hostSpec)
    await pullWeights(guest, guestSpec)
    // RED: the host skipped the name it believes it already has — zero pieces.
    expect(host.binarySends, 'the torn file must be re-served from the host').toBeGreaterThan(0)
  })

  it('B2: an OLD guest sending bare names is still served by name (compat)', async () => {
    // The old protocol sent `have: string[]`. A new host must keep skipping
    // what such a guest claims it holds, or every old guest re-pulls the
    // whole model on upgrade.
    const { host, guest, guestFiles } = setup(HOST_BYTES.slice(), HOST_BYTES)
    serveWeights(host, hostSpec)
    guest.send(JSON.stringify({ type: 'pull', have: ['shard.bin'] }))
    await new Promise((r) => setTimeout(r, 20))
    expect(host.binarySends, 'an old guest’s name-only claim still skips').toBe(0)
    expect(guestFiles.get('shard.bin')).toEqual(HOST_BYTES)
  })

  it('A3: a missing file is pulled and counted once (normal path)', async () => {
    const guestFiles: Files = new Map()
    const hostFiles: Files = new Map([['shard.bin', HOST_BYTES]])
    const root = makeRoot({
      [opfsDirFor(hostSpec)]: hostFiles,
      [opfsDirFor(guestSpec)]: guestFiles,
    })
    vi.stubGlobal('navigator', { storage: { getDirectory: async () => root } })
    const { host, guest } = channelPair()
    serveWeights(host, hostSpec)
    const result = await pullWeights(guest, guestSpec)
    expect(host.binarySends).toBeGreaterThan(0)
    expect(result.files).toBe(1)
    expect(result.bytes).toBe(1000)
    expect(guestFiles.get('shard.bin')).toEqual(HOST_BYTES)
  })

  it('B: a complete local file is skipped and left untouched (control)', async () => {
    const { host, guest, guestFiles } = setup(HOST_BYTES.slice(), HOST_BYTES)
    serveWeights(host, hostSpec)
    const result = await pullWeights(guest, guestSpec)
    expect(host.binarySends, 'nothing to re-serve for a complete file').toBe(0)
    expect(result.files, 'already-complete file counted once').toBe(1)
    expect(result.bytes, 'no bytes transferred for a no-op pull').toBe(0)
    expect(guestFiles.get('shard.bin')).toEqual(HOST_BYTES)
  })

  it('C: same-length damage is invisible to size-based repair (characterized boundary)', async () => {
    // Right size, wrong content: sizes match, so a size-aware resume still
    // skips it — the per-piece SHA never hashes an EXISTING local file.
    // Distinct from A (short → repaired) and D (the loader layer below).
    const { host, guest, guestFiles } = setup(DAMAGED_BYTES.slice(), HOST_BYTES)
    serveWeights(host, hostSpec)
    await pullWeights(guest, guestSpec)
    expect(host.binarySends, 'size-based repair cannot see same-length damage').toBe(0)
    expect(guestFiles.get('shard.bin'), 'the damaged bytes are still there').toEqual(DAMAGED_BYTES)
    expect(guestFiles.get('shard.bin')).not.toEqual(HOST_BYTES)
  })

  it('D: loader validation — MLX and MLC both reject torn cached bytes (size-checked)', () => {
    const mlx = readFileSync(resolve(SRC, 'weight-loader-mlx.ts'), 'utf8')
    expect(mlx, 'MLX validates the cached buffer and refetches torn entries')
      .toContain('cached.byteLength === want')
    const mlc = readFileSync(resolve(SRC, 'weight-loader.ts'), 'utf8')
    // Both loaders now size-check cached bytes before trusting them. Same-length
    // corruption is still invisible to size-only checks (see case C).
    expect(mlc, 'the MLC Tier-1 OPFS path must size-check before returning cached bytes')
      .toMatch(/Tier 1: OPFS[\s\S]{0,220}usable\(fromOPFS/)
    expect(mlc, 'MLC fetchShard must accept a required minBytes bound')
      .toMatch(/minBytes\s*=\s*1/)
  })
})
