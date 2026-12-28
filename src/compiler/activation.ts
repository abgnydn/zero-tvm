export type HiddenAct = 'silu' | 'gelu_tanh'

export function activationGateExpr(act: HiddenAct, v = 'gate_val'): string {
  if (act === 'gelu_tanh') {
    // GELU tanh approximation (Gemma3): 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    return `0.5 * ${v} * (1.0 + tanh(0.7978845608028654 * (${v} + 0.044715 * ${v} * ${v} * ${v})));`
  }
  // SiLU (default): x * sigmoid(x)
  return `${v} * (1.0 / (1.0 + exp(-${v})));`
}

export function activationMulSrc(spec: { hiddenAct?: HiddenAct }, src: string): string {
  const act = spec.hiddenAct ?? 'silu'
  if (act === 'silu') return src
  let out = src
  // fused_ffn / silu_mul form
  out = out.replace(
    'let silu_gate : f32 = gate_val * (1.0 / (1.0 + exp(-gate_val)));',
    `let silu_gate : f32 = ${activationGateExpr(act, 'gate_val')}`,
  )
  // fused_ffn_tiled_sg form (g0..g3)
  for (const n of ['0', '1', '2', '3']) {
    const v = `g${n}`
    out = out.replace(
      `let silu${n} = ${v} * (1.0 / (1.0 + exp(-${v})));`,
      `let silu${n} = ${activationGateExpr(act, v)}`,
    )
  }
  if (out === src) throw new Error(`activationMulSrc: no SiLU pattern found for act=${act}`)
  return out
}
