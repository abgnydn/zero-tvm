import test from 'node:test'
import assert from 'node:assert/strict'
import { runBatch } from '../src/batch.mjs'

test('preserves input order when a later item finishes first', async () => {
  const delays = [30, 1, 20, 1, 10]
  const worker = async (item) => {
    await new Promise((resolve) => setTimeout(resolve, delays[item]))
    return item * 10
  }
  const result = await runBatch([0, 1, 2, 3, 4], worker, 2)
  assert.deepEqual(result, [0, 10, 20, 30, 40])
})
