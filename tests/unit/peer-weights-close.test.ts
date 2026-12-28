/**
 * pullWeights must settle when the weights channel closes/errors mid-transfer.
 *
 * Real serveWeights() + real pullWeights() over a fake loopback channel and
 * fake OPFS. No browser, no GPU, no weights.
 *
 * Red on the unfixed code: pullWeights registers only a 'message' listener,
 * so a channel close/error without a pull-done/pull-error leaves the promise
 * pending forever (the share UI stays stuck at "copying...").
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { pullWeights, serveWeights } from '../../src/zero-tvm/peer-weights.ts'
import { opfsDirFor } from '../../src/zero-tvm/model-registry.ts'
import type { ModelSpec } from '../../src/compiler/model-spec.js'

const hostSpec = { id: 'host-model' } as ModelSpec
const guestSpec = { id: 'guest-model' } as ModelSpec
const bytes = (len: number, fill: (i: number) => number) => Uint8Array.from({ length: len }, (_, i) => fill(i))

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
        write: async (d: unknown) => { staged = d instanceof Uint8Array ? d.slice() : new Uint8Array(d as ArrayBuffer) },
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

function channelPair() {
  const make = () => {
    const listeners = new Map<string, Array<(e: any) => void>>()
    const ep: any = {
      readyState: 'open',
      binaryType: '',
      bufferedAmount: 0,
      bufferedAmountLowThreshold: 0,
      sent: 0,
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
        ep.sent++
        const target = ep.peer
        queueMicrotask(() => {
          if (target.readyState !== 'open') return
          for (const fn of [...(target.listeners.get('message') ?? [])]) fn({ data })
        })
      },
      emit(type: string, ev: any = {}) {
        for (const fn of [...(listeners.get(type) ?? [])]) fn(ev)
      },
      close() {
        if (ep.readyState === 'closed') return
        ep.readyState = 'closed'
        ep.emit('close', {})
        if (ep.peer && ep.peer.readyState !== 'closed') {
          ep.peer.readyState = 'closed'
          ep.peer.emit('close', {})
        }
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

const HOST_BYTES = bytes(1000, (i) => (i * 7 + 3) % 256)

function setup() {
  const hostFiles: Files = new Map([['shard.bin', HOST_BYTES]])
  const guestFiles: Files = new Map()
  const root = makeRoot({
    [opfsDirFor(hostSpec)]: hostFiles,
    [opfsDirFor(guestSpec)]: guestFiles,
  })
  vi.stubGlobal('navigator', { storage: { getDirectory: async () => root } })
  return { ...channelPair(), guestFiles }
}

async function outcome(p: Promise<unknown>, ms = 200): Promise<string> {
  return Promise.race([
    p.then((v) => `resolved:${JSON.stringify(v)}`, (e) => `rejected:${e instanceof Error ? e.message : String(e)}`),
    new Promise<string>((r) => setTimeout(() => r('pending'), ms)),
  ])
}

describe('pullWeights channel close/error settlement', () => {
  afterEach(() => { vi.unstubAllGlobals() })

  it('rejects when the host closes the channel mid-transfer (no pull-done)', async () => {
    const { host, guest } = setup()
    serveWeights(host, hostSpec)

    let msgCount = 0
    let closeAfter = 1
    let closed = false
    const origAdd = guest.addEventListener.bind(guest)
    guest.addEventListener = (type: string, fn: (e: any) => void) => {
      if (type === 'message') {
        return origAdd(type, (e: any) => {
          msgCount++
          fn(e)
          if (!closed && msgCount >= closeAfter) {
            closed = true
            // close after the first data frame has been processed
            host.close()
          }
        })
      }
      return origAdd(type, fn)
    }

    const result = await outcome(pullWeights(guest, guestSpec))
    expect(result).toMatch(/^rejected:/)
    expect(result).not.toBe('pending')
  })

  it('rejects when the datachannel emits error', async () => {
    const { host, guest } = setup()
    serveWeights(host, hostSpec)
    // Prevent messages from completing the pull; then surface a channel error.
    guest.addEventListener = ((orig) => (type: string, fn: (e: any) => void) => {
      if (type === 'message') return // swallow: pull would otherwise finish normally
      return orig(type, fn)
    })(guest.addEventListener.bind(guest))
    guest.send = (data: string | ArrayBuffer) => {
      // deliver the pull request so host starts, but guest won't process replies
      queueMicrotask(() => { for (const fn of [...(host.listeners.get('message') ?? [])]) fn({ data }) })
      queueMicrotask(() => { guest.readyState = 'closed'; guest.emit('error', { error: new Error('boom') }) })
    }

    const result = await outcome(pullWeights(guest, guestSpec))
    expect(result).toMatch(/^rejected:/)
    expect(result).not.toBe('pending')
  })

  it('still resolves on normal completion (control)', async () => {
    const { host, guest, guestFiles } = setup()
    serveWeights(host, hostSpec)

    const result = await pullWeights(guest, guestSpec)
    expect(result.bytes).toBe(HOST_BYTES.byteLength)
    expect(guestFiles.get('shard.bin')).toEqual(HOST_BYTES)
  })

  it('still rejects on pull-error message (control)', async () => {
    const { guest } = setup() // no serveWeights -> no host answer except manual
    // Manually drive: respond with pull-error
    guest.addEventListener = ((orig) => (type: string, fn: (e: any) => void) => {
      orig(type, fn)
      if (type === 'message') {
        queueMicrotask(() => fn({ data: JSON.stringify({ type: 'pull-error', message: 'nope' }) }))
      }
    })(guest.addEventListener.bind(guest))
    // also make send no-op so it doesn't fail
    guest.send = () => {}
    await expect(pullWeights(guest, guestSpec)).rejects.toThrow(/nope/)
  })
})
