# ring-buffer

A fixed-capacity FIFO ring buffer used by the telemetry sampler.

Contract:

- `new RingBuffer(capacity)` holds at most `capacity` items.
- `push(value)` appends `value`; when the buffer is over capacity the oldest
  item is evicted immediately, so `toArray().length` never exceeds `capacity`.
- `toArray()` returns a copy of the items, oldest to newest.
