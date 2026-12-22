import test from 'node:test'
import assert from 'node:assert/strict'
import { RingBuffer } from '../src/ring-buffer.mjs'

test('keeps insertion order within capacity', () => {
  const b = new RingBuffer(3)
  b.push('a').push('b').push('c')
  assert.deepEqual(b.toArray(), ['a', 'b', 'c'])
})

test('returns a copy from toArray', () => {
  const b = new RingBuffer(2)
  b.push('x')
  const copy = b.toArray()
  copy.push('mutated')
  assert.deepEqual(b.toArray(), ['x'])
})

test('reports size', () => {
  const b = new RingBuffer(3)
  assert.equal(b.size, 0)
  b.push('a')
  assert.equal(b.size, 1)
})
