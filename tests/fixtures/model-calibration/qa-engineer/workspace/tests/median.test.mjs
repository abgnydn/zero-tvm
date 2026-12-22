import test from 'node:test'
import assert from 'node:assert/strict'
import { median } from '../src/median.mjs'

test('returns the middle value for odd length', () => {
  assert.equal(median([3, 1, 2]), 2)
})

test('averages the two middle values for even length', () => {
  assert.equal(median([4, 1, 3, 2]), 2.5)
})

test('throws on an empty array', () => {
  assert.throws(() => median([]), /empty/)
})
