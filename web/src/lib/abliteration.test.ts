import { describe, expect, it } from 'vitest';
import {
  hgnScreen,
  parseDirection,
  parseSearch,
  percent,
  score,
  type HgnScreenReceipt,
} from './abliteration';

const layers = [{ layer: 3, held_out_margin: 1, norm: 2 }];
const fitted = { model_id: 'm', behavior: 'slop', contrast_sha256: 'c', fit: { layers } };
const imported = {
  model_id: 'm',
  origin: 'imported',
  import: { manifest: {}, imported_at_ms: 1 },
  fit: { layers },
};
const reply = (direction: unknown) => ({ id: 'd', version: 1, direction });

describe('a direction from the controller', () => {
  it('takes a fitted and an imported direction', () => {
    expect(parseDirection(reply(fitted)).direction).toEqual(fitted);
    expect(parseDirection(reply(imported)).direction).toEqual(imported);
  });

  it.each([
    null,
    { id: 'd', version: '1', direction: fitted },
    reply({ ...fitted, behavior: undefined }),
    reply({ ...fitted, fit: { layers: [{ layer: '3' }] } }),
    reply({ ...imported, import: { manifest: {} } }),
  ])('refuses %o', (raw) => {
    expect(() => parseDirection(raw)).toThrow('unknown format');
  });
});

const hgn: HgnScreenReceipt = {
  direction_id: 'd',
  behavior: 'slop',
  contrast_sha256: 'c',
  first_layer: 2,
  last_layer: 9,
  targets: ['mlp'],
  pareto: [0],
  selected: [0],
  scores: { marker: 'x', prompts: 8, parent_hits: 4, trials: [] },
};

describe('a search receipt', () => {
  it('keeps only the children that have both intervals', () => {
    const child = { id: 'c', parent_wilson95: [0, 1], child_wilson95: [0, 1] };
    const parsed = parseSearch('search_ablation', {
      screen: { trials: [], pareto: [], selected: [] },
      children: [child, { id: 'half' }],
    });
    expect(parsed).toMatchObject({
      backend: '',
      finding: '',
      failure: undefined,
      children: [child],
    });
  });

  it('is null for a reply that the view cannot loop over', () => {
    for (const raw of [null, {}, { screen: {} }, { screen: { trials: [] } }])
      expect(parseSearch('search_ablation', raw)).toBeNull();
    expect(
      parseSearch('screen_hgn_ablation', { scores: { trials: [] }, pareto: [], selected: [] }),
    ).toBeNull();
  });

  it('shows an HGN forward screen as a search without children', () => {
    const parsed = parseSearch('screen_hgn_ablation', hgn);
    expect(parsed).toEqual(hgnScreen(hgn));
    expect(parsed).toMatchObject({
      backend: 'cpu',
      children: [],
      hgn: { layerRange: 'layers 2 to 9' },
      screen: { screen_sha256: 'c', prompts: 8 },
    });
    expect(hgnScreen({ ...hgn, first_layer: null }).hgn?.layerRange).toBe('all layers');
  });
});

it('formats a rate and a score', () => {
  expect(percent(0.12345)).toBe('12.35%');
  expect([score(0), score(0.000123456789)]).toEqual(['0', '0.000123457']);
});
