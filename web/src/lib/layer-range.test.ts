import { expect, it } from 'vitest';
import { layerRange } from './layer-range';

const layers = Array.from({ length: 80 }, (_, i) => i);

it('does not read a blank bound as layer 0', () => {
  expect(layerRange(layers, null, 3)).toEqual({
    layers: [],
    problem: 'Enter the first layer, from 0 to 79.',
  });
  expect(layerRange(layers, 3, undefined)).toEqual({
    layers: [],
    problem: 'Enter the last layer, from 0 to 79.',
  });
  expect(layerRange(layers, null, null).problem).toBe(
    'Enter the first and last layer, from 0 to 79.',
  );
});

it('refuses a bound outside the model', () => {
  for (const [from, to] of [
    [200, 300],
    [0, 80],
    [-1, 3],
    [0.5, 3],
  ]) {
    expect(layerRange(layers, from, to)).toEqual({
      layers: [],
      problem: 'Use whole layer numbers from 0 to 79.',
    });
  }
});

it('returns the listed layers in either bound order', () => {
  expect(layerRange([0, 2, 4, 6], 5, 1)).toEqual({ layers: [2, 4], problem: '' });
  expect(layerRange([], 0, 0).problem).toBe('No layers are listed.');
});
