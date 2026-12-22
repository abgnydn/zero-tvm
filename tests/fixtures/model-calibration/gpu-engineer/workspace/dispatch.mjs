export function dispatchShape(n) {
  return {
    workgroups: [Math.ceil(n / 128), 1, 1],
  }
}
