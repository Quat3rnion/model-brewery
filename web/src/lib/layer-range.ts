type Bound = number | null | undefined;

/** The listed layers from one bound to the other, or the reason why the range cannot be used. */
export function layerRange(
  layers: readonly number[],
  from: Bound,
  to: Bound,
): { layers: number[]; problem: string } {
  const [min, max] = [Math.min(...layers), Math.max(...layers)];
  const fail = (problem: string) => ({ layers: [], problem });
  if (!layers.length) return fail('No layers are listed.');
  if (from == null && to == null)
    return fail(`Enter the first and last layer, from ${min} to ${max}.`);
  if (from == null) return fail(`Enter the first layer, from ${min} to ${max}.`);
  if (to == null) return fail(`Enter the last layer, from ${min} to ${max}.`);
  if (![from, to].every((n) => Number.isInteger(n) && n >= min && n <= max))
    return fail(`Use whole layer numbers from ${min} to ${max}.`);
  const [a, b] = from <= to ? [from, to] : [to, from];
  return { layers: layers.filter((n) => n >= a && n <= b), problem: '' };
}
