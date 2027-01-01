import { isDtype, type TensorInfo } from './weightmap';

const LAYER_PREFIX =
  /^(?:(?:language_model\.)?model\.layers|transformer\.h|gpt_neox\.layers|model\.decoder\.layers)\.(0|[1-9]\d*)\.(.+)$/;

// Only the inventory preflight. The exporter checks these against the source
// config and checks the actual values, output size and archive before writing.
export function trellisProblem(
  layer: number,
  tensors: ReadonlyMap<string, TensorInfo>,
): string | null {
  let found = 0;
  for (const [name, t] of tensors) {
    const match = LAYER_PREFIX.exec(name);
    if (!match || Number(match[1]) !== layer) continue;
    if (t.shape.length < 2) continue;
    found++;
    if (!isDtype(t.dtype)) return `${match[2]} must use BF16, F16 or F32.`;
    if (t.shape.length !== 2 || t.shape.some((n) => n <= 0 || n % 128 !== 0)) {
      return `${match[2]} needs two dimensions divisible by 128; found ${t.shape.join(' × ')}.`;
    }
  }
  return found > 0 ? null : `Layer ${layer} has no 2D weight matrices.`;
}
