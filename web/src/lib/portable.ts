import { obj } from './reports';

export interface PortableTensor {
  name: string;
  dtype: string;
  shape: number[];
  bytes: number;
  values?: (number | string | boolean | null)[];
}

export interface PortableReport {
  format: string;
  total: number;
  offset: number;
  next_offset: number | null;
  tensors: PortableTensor[];
}

const index = (n: unknown): n is number =>
  typeof n === 'number' && Number.isSafeInteger(n) && n >= 0;

function tensor(value: unknown): value is PortableTensor {
  const t = obj(value);
  return (
    !!t &&
    typeof t.name === 'string' &&
    !!t.name &&
    typeof t.dtype === 'string' &&
    index(t.bytes) &&
    Array.isArray(t.shape) &&
    t.shape.every(index) &&
    (t.values == null ||
      (Array.isArray(t.values) &&
        t.values.length <= 1024 &&
        t.values.every(
          (v) =>
            v === null || typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean',
        )))
  );
}

export function portableReport(result: unknown): PortableReport | null {
  const r = obj(obj(result)?.report);
  if (
    !r ||
    typeof r.format !== 'string' ||
    !index(r.total) ||
    !index(r.offset) ||
    !(
      r.next_offset === null ||
      (index(r.next_offset) && r.next_offset > r.offset && r.next_offset < r.total)
    ) ||
    !Array.isArray(r.tensors) ||
    r.tensors.length > 128 ||
    !r.tensors.every(tensor)
  )
    return null;
  return {
    format: r.format,
    total: r.total,
    offset: r.offset,
    next_offset: r.next_offset,
    tensors: r.tensors,
  };
}
