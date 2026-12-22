export class RingBuffer {
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new Error('capacity must be a positive integer')
    }
    this.capacity = capacity
    this.items = []
  }

  push(value) {
    // Check capacity before appending so a normal push does not shift an
    // already-shifted array.
    if (this.items.length > this.capacity) this.items.shift()
    this.items.push(value)
    return this
  }

  get size() {
    return this.items.length
  }

  toArray() {
    return [...this.items]
  }
}
