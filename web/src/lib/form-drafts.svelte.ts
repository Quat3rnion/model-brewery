import { Checklist } from './checklist';
import type { PatchForm, TraceRole } from './weightspace';

/**
 * Form drafts that survive route switches in this browser tab.
 *
 * After a successful submit, the view marks the section as submitted rather
 * than clearing fields immediately so duplicate-submission / "Queue another"
 * flows keep the button enabled while the operator remains on the page. When
 * the view unmounts (route switch) after a clean submit, `flushSubmitted()`
 * resets the submitted section so the next visit starts fresh.
 */

export class TraceDraft {
  model = $state('');
  host = $state('');
  prompts = $state<string[]>(['']);
  layers = $state('0-3');
  roles = $state<TraceRole[]>(['l_out']);
  positions = $state('0-7');
  topK = $state(5);
  capMiB = $state<number | null>(null);
  fullDump = $state(false);
  hidden = $state<number | null>(null);
  heads = $state<number | null>(null);
  artifactId = $state('');
  artifactVersion = $state(1);
  patches = $state<PatchForm[]>([]);
  ablate = $state(false);
  ablationLayer = $state<number | undefined>(0);
  ablationExpert = $state<number | undefined>(undefined);
  ablationPositions = $state('0');
  submitted = false;

  reset() {
    this.model = '';
    this.host = '';
    this.prompts = [''];
    this.layers = '0-3';
    this.roles = ['l_out'];
    this.positions = '0-7';
    this.topK = 5;
    this.capMiB = null;
    this.fullDump = false;
    this.hidden = null;
    this.heads = null;
    this.artifactId = '';
    this.artifactVersion = 1;
    this.patches = [];
    this.ablate = false;
    this.ablationLayer = 0;
    this.ablationExpert = undefined;
    this.ablationPositions = '0';
    this.submitted = false;
  }

  markSubmitted() {
    this.submitted = true;
  }

  flushSubmitted() {
    if (this.submitted) this.reset();
  }
}

export class EvaluateDraft {
  // Generate
  gBundle = $state('');
  gHost = $state('');
  gMode = $state<'saved' | 'text'>('saved');
  gPromptId = $state('');
  gText = $state('');
  gMaxTokens = $state<number | undefined>(undefined);
  gSubmitted = false;

  // Evaluate
  eBundle = $state('');
  eHost = $state('');
  eBaseMode = $state<'none' | 'file' | 'source'>('none');
  eBaseFile = $state('');
  eSource = $state('');
  eSubmitted = false;

  // Baseline / Reference
  bMode = $state<'file' | 'source'>('file');
  bFile = $state('');
  bHost = $state('');
  bSource = $state('');
  bSubmitted = false;

  resetGenerate() {
    this.gBundle = '';
    this.gHost = '';
    this.gMode = 'saved';
    this.gPromptId = '';
    this.gText = '';
    this.gMaxTokens = undefined;
    this.gSubmitted = false;
  }

  resetEvaluate() {
    this.eBundle = '';
    this.eHost = '';
    this.eBaseMode = 'none';
    this.eBaseFile = '';
    this.eSource = '';
    this.eSubmitted = false;
  }

  resetBaseline() {
    this.bMode = 'file';
    this.bFile = '';
    this.bHost = '';
    this.bSource = '';
    this.bSubmitted = false;
  }

  flushSubmitted() {
    if (this.gSubmitted) this.resetGenerate();
    if (this.eSubmitted) this.resetEvaluate();
    if (this.bSubmitted) this.resetBaseline();
  }
}

export class BenchmarksDraft {
  hostId = $state('');
  target = $state('');
  selection = new Checklist();
  suiteFilter = $state('');
  submitted = false;

  clearSelection() {
    this.selection.remove(this.selection.ids.map((id) => ({ id })));
  }

  reset() {
    this.hostId = '';
    this.target = '';
    this.clearSelection();
    this.suiteFilter = '';
    this.submitted = false;
  }

  markSubmitted() {
    this.submitted = true;
  }

  flushSubmitted() {
    if (this.submitted) this.reset();
  }
}

export class TransfersDraft {
  dest = $state('');
  selection = new Checklist();
  txFilter = $state('');
  copySubmitted = false;

  cleanHost = $state('');
  digest = $state('');
  cleanupSubmitted = false;

  clearSelection() {
    this.selection.remove(this.selection.ids.map((id) => ({ id })));
  }

  resetCopy() {
    this.dest = '';
    this.clearSelection();
    this.txFilter = '';
    this.copySubmitted = false;
  }

  resetCleanup() {
    this.cleanHost = '';
    this.digest = '';
    this.cleanupSubmitted = false;
  }

  flushSubmitted() {
    if (this.copySubmitted) this.resetCopy();
    if (this.cleanupSubmitted) this.resetCleanup();
  }
}

export class AgentDraft {
  goal = $state('');
  modelId = $state('');

  reset() {
    this.goal = '';
    this.modelId = '';
  }
}

export const traceDraft = new TraceDraft();
export const evaluateDraft = new EvaluateDraft();
export const benchmarksDraft = new BenchmarksDraft();
export const transfersDraft = new TransfersDraft();
export const agentDraft = new AgentDraft();
