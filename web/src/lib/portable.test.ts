import { expect, test } from 'vitest';
import { portableReport } from './portable';

test('portable reports accept scalar tensors and reject malformed shapes or non-advancing pages', () => {
  const scalar = { name: 'scale', dtype: 'float64', shape: [], bytes: 8, values: [0] };
  const report = { format: 'ONNX', total: 1, offset: 0, next_offset: null, tensors: [scalar] };
  expect(portableReport({ report })).toEqual(report);
  const mask = { ...report, tensors: [{ ...scalar, dtype: 'BOOL', bytes: 1, values: [false] }] };
  expect(portableReport({ report: mask })).toEqual(mask);
  expect(portableReport({ report: { ...report, next_offset: 0 } })).toBeNull();
  expect(
    portableReport({ report: { ...report, tensors: [{ ...scalar, shape: [-1] }] } }),
  ).toBeNull();
  expect(portableReport({})).toBeNull();
});
