export class RingBuffer {
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new Error('capacity must be a positive integer')
    }
    this.capacity = capacity
    this.items = []
  }

  push(value) {
    this.items.push(value)
    if (this.items.length > this.capacity) this.items.shift()
    return this
  }

  toArray() {
    return [...this.items]
  }
}
