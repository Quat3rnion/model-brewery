import type { ConvertForm } from './convert';
import type { GgufDraft } from '../components/GgufConvert.svelte';
import type { RecipeDraft } from '../components/LayerRecipe.svelte';

export const emptyForm = (): ConvertForm => ({
  source: '',
  bundle: '',
  extras: { assets: '', ngram: '', vision: '', mtp: '' },
  host: '',
  anyHost: false,
  profile: '',
  ht_backend: '',
  i4r_backend: '',
  q4cp_backend: '',
  decode_backend: '',
  seed: null,
  threads: null,
  ht_beam: null,
});
export const emptyRecipe = (): RecipeDraft => ({ defaultType: 'BF16', overrides: {}, assetId: '' });
const emptyGguf = (): GgufDraft => ({ choice: '', assets: '', imatrix: '', threads: null });

/**
 * The Convert forms. They live outside the view, so the entries stay when the
 * operator opens Profiles to make a custom profile and then comes back. A page
 * reload clears them.
 */
class ConvertDraft {
  form = $state(emptyForm());
  host = $state('');
  anyHost = $state(false);
  ggufSource = $state('');
  gguf = $state(emptyGguf());
  layerSource = $state('');
  recipe = $state(emptyRecipe());
  strataSource = $state('');

  /** Start a new form for a source that a link names. Keep the entries for the same source. */
  link(source: string, gguf: boolean) {
    if (gguf) {
      if (source !== this.ggufSource) this.gguf = emptyGguf();
    } else if (source !== this.form.source) {
      this.form = emptyForm();
      this.host = '';
      this.anyHost = false;
    }
  }
}

export const convertDraft = new ConvertDraft();
