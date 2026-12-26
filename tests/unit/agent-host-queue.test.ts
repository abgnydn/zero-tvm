import { describe, expect, it } from 'vitest'
import { HostJobQueue, postTerminal } from '../../src/zero-tvm/agent-host-queue'

const j = (id: string) => ({ id })

describe('postTerminal', () => {
  it('reports delivered vs lost terminal POST', async () => {
    const errs: unknown[] = []
    expect(await postTerminal(async () => ({ ok: true }), { type: 'done' }, (e) => errs.push(e))).toBe(true)
    expect(await postTerminal(async () => ({ ok: false }), { type: 'done' }, (e) => errs.push(e))).toBe(false)
    expect(await postTerminal(async () => { throw new Error('network down') }, { type: 'done' }, (e) => errs.push(e))).toBe(false)
    expect(errs).toHaveLength(1)
    expect((errs[0] as Error).message).toBe('network down')
  })
})

describe('HostJobQueue', () => {
  it('dedupes active and queued jobs', () => {
    const q = new HostJobQueue<{ id: string }>(4)
    expect(q.accept(j('a'))).toBe('start')
    expect(q.accept(j('a'))).toBe('drop')
    expect(q.accept(j('b'))).toBe('queued')
    expect(q.accept(j('b'))).toBe('drop')
    expect(q.activeJobId).toBe('a')
    expect(q.localQueue.map((x) => x.id)).toEqual(['b'])
  })

  it('records recentDone only on delivered terminal and allows retry on lost terminal', () => {
    const q = new HostJobQueue<{ id: string }>(4)
    q.accept(j('a'))
    q.accept(j('b'))

    const next = q.finish('a', true)
    expect(next?.id).toBe('b')
    expect(q.recentDone.has('a')).toBe(true)
    expect(q.busy).toBe(false)
    expect(q.activeJobId).toBe(null)
    expect(q.accept(next!)).toBe('start')
    expect(q.accept(j('a'))).toBe('drop') // replay after delivered terminal

    q.finish('b', false)
    expect(q.recentDone.has('b')).toBe(false)
    expect(q.accept(j('b'))).toBe('start') // genuine retry after lost terminal
  })

  it('evicts oldest recentDone and keeps distinct ids', () => {
    const q = new HostJobQueue<{ id: string }>(2)
    q.accept(j('a')); q.finish('a', true)
    q.accept(j('b')); q.finish('b', true)
    q.accept(j('c')); q.finish('c', true)
    expect(q.recentDone.size).toBe(2)
    expect(q.recentDone.has('a')).toBe(false)
    expect(q.recentDone.has('b')).toBe(true)
    expect(q.recentDone.has('c')).toBe(true)
    expect(q.accept(j('a'))).toBe('start')

    q.finish('a', true)
    expect(q.busy).toBe(false)
    expect(q.activeJobId).toBe(null)
    expect(q.localQueue).toEqual([])
  })
})
