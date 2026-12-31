import { describe, expect, it } from 'vitest';
import {
  AgentDraft,
  BenchmarksDraft,
  EvaluateDraft,
  TraceDraft,
  TransfersDraft,
} from './form-drafts.svelte';

describe('form-drafts', () => {
  it('preserves TraceDraft across visits and flushes only after submit', () => {
    const draft = new TraceDraft();
    draft.model = 'gguf-a';
    draft.prompts = ['Hello'];
    draft.layers = '0-8';
    draft.fullDump = true;

    draft.flushSubmitted();
    expect(draft.model).toBe('gguf-a');
    expect(draft.prompts).toEqual(['Hello']);

    draft.markSubmitted();
    draft.flushSubmitted();
    expect(draft.model).toBe('');
    expect(draft.prompts).toEqual(['']);
    expect(draft.layers).toBe('0-3');
    expect(draft.fullDump).toBe(false);
    expect(draft.submitted).toBe(false);
  });

  it('flushes each EvaluateDraft section independently', () => {
    const draft = new EvaluateDraft();
    draft.gBundle = 'bundle-a';
    draft.gMode = 'text';
    draft.gText = 'Draft prompt';
    draft.eBundle = 'bundle-a';
    draft.eBaseMode = 'file';
    draft.eBaseFile = 'ref-1';
    draft.bMode = 'source';
    draft.bHost = 'worker-a';
    draft.bSource = 'ep-1';

    draft.gSubmitted = true;
    draft.flushSubmitted();
    expect(draft.gBundle).toBe('');
    expect(draft.gText).toBe('');
    expect(draft.gMode).toBe('saved');
    // Unsubmitted sections remain intact.
    expect(draft.eBundle).toBe('bundle-a');
    expect(draft.bSource).toBe('ep-1');

    draft.eSubmitted = true;
    draft.bSubmitted = true;
    draft.flushSubmitted();
    expect(draft.eBundle).toBe('');
    expect(draft.eBaseMode).toBe('none');
    expect(draft.bHost).toBe('');
    expect(draft.bMode).toBe('file');
  });

  it('preserves BenchmarksDraft selections and resets cleanly on submit flush', () => {
    const draft = new BenchmarksDraft();
    draft.hostId = 'worker-a';
    draft.target = 'ep-1';
    draft.selection.set('smoke', 'Smoke', true);
    draft.suiteFilter = 'sm';

    draft.flushSubmitted();
    expect(draft.selection.ids).toEqual(['smoke']);

    draft.markSubmitted();
    draft.flushSubmitted();
    expect(draft.hostId).toBe('');
    expect(draft.target).toBe('');
    expect(draft.selection.ids).toEqual([]);
    expect(draft.suiteFilter).toBe('');
  });

  it('preserves TransfersDraft copy and cleanup sections independently', () => {
    const draft = new TransfersDraft();
    draft.dest = 'worker-b';
    draft.selection.set('gguf-a', 'Fixture GGUF', true);
    draft.cleanHost = 'worker-a';
    draft.digest = 'a'.repeat(64);

    draft.copySubmitted = true;
    draft.flushSubmitted();
    expect(draft.dest).toBe('');
    expect(draft.selection.ids).toEqual([]);
    expect(draft.cleanHost).toBe('worker-a');

    draft.cleanupSubmitted = true;
    draft.flushSubmitted();
    expect(draft.cleanHost).toBe('');
    expect(draft.digest).toBe('');
  });

  it('preserves and resets AgentDraft', () => {
    const draft = new AgentDraft();
    draft.goal = 'Check refusals';
    draft.modelId = 'source-a';
    draft.reset();
    expect(draft.goal).toBe('');
    expect(draft.modelId).toBe('');
  });
});
