import test from 'node:test'
import assert from 'node:assert/strict'
import { slugify } from '../src/slugify.mjs'

test('lowercases and hyphenates spaces', () => {
  assert.equal(slugify('Hello World'), 'hello-world')
})

test('collapses punctuation runs', () => {
  assert.equal(slugify('Hello, World'), 'hello-world')
})

test('keeps existing hyphens', () => {
  assert.equal(slugify('Already-Slug'), 'already-slug')
})

test('strips leading and trailing punctuation (reported bug)', () => {
  assert.equal(slugify('  Hello, World!  '), 'hello-world')
})
