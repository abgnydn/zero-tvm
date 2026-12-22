# scale kernel fixture

`shader.wgsl` doubles every element of `input` into `output`.
The host dispatches one workgroup per 128 elements (`dispatch.mjs`).

Symptom: for n = 1024, output[0..511] is correct and output[512..1023] stays 0.
