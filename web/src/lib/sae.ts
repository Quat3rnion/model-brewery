// Sparse autoencoder versions (SaeArtifact in api/openapi.json), without weights.
import { obj } from './reports';

export interface SaeVersion {
  id: string;
  version: number;
  name: string;
  model_id: string;
  layer: number;
  role: string;
  d_sae: number;
  created_at_ms: number;
  weights_bytes: number;
  /** The operator removed the weights of this version. */
  removed_at_ms?: number;
}

export function parseSaeVersion(raw: unknown): SaeVersion {
  const r = obj(raw);
  const text = (['id', 'name', 'model_id', 'role'] as const).every(
    (k) => typeof r?.[k] === 'string',
  );
  const numbers = (['version', 'layer', 'd_sae', 'created_at_ms', 'weights_bytes'] as const).every(
    (k) => typeof r?.[k] === 'number',
  );
  if (!r || !text || !numbers)
    throw new Error('The controller sent an SAE record in an unknown format.');
  return r as unknown as SaeVersion;
}

export function parseSaes(raw: unknown): SaeVersion[] {
  if (!Array.isArray(raw))
    throw new Error('The controller sent the SAE list in an unknown format.');
  return raw.map(parseSaeVersion);
}
