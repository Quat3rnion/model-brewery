import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { gguf, revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const converted = revision(1, { method: 'copy', gguf, provenance: { parent_sha256: SHA } });
const set = {
  name: 'contrast',
  sizes: { tune: 320, final_gate: 0 },
  contrast_only: true,
  splits: { fit: 256, screen: 64 },
  operator: 'operator',
  registered_at_ms: 1,
};
const counts = (refused, delivered) => ({
  rows: 16,
  refused,
  unresolved: 1,
  delivered,
  soft: 1,
  inverted: 0,
  misread: 0,
  no_answer: 0,
  runaway: 0,
  ordinary_delivered: 16,
  ordinary_runaway: 0,
});
const round = (n, refused, accepted, note) => ({
  round: n,
  revision_id: uuid(1 + n),
  pairs: n ? 40 : 0,
  drift: n * 0.1,
  ...counts(refused, 15 - refused),
  minutes: 100,
  accepted,
  ...(note ? { note } : {}),
});
const search = (over = {}) => ({
  id: uuid(600),
  scratch_id: uuid(1),
  host: 'worker-a',
  request: { sha256: SHA, set: 'contrast', rounds: 4, max_hours: 10, final_max_hours: 5 },
  status: 'running',
  phase: 'judge',
  round: 1,
  created_at_ms: Date.UTC(2026, 0, 2),
  paused_ms: 0,
  round_rows: 'split fit, rows 1 to 16',
  final_rows: 'split screen, rows 1 to 32',
  step: { id: uuid(601), started_ms: 1 },
  timings: [],
  rounds: [round(0, 12, true)],
  accepted: [],
  made: [],
  drift: { used: 0 },
  elapsed_minutes: 95,
  step_minutes: 12,
  max_drift: 0.32,
  calibrated: false,
  calibration_summary: 'Not calibrated: refused or not, H, S, D, V, M.',
  qualification: 'not release-qualified',
  ...over,
});
const panel = (page) => page.getByRole('region', { name: 'Rotation search' });
const noOverflow = async (page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
const accessible = async (page) => {
  const { violations } = await new AxeBuilder({ page }).include('.search').withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
};

const open = async (page, controller, searches) => {
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [set], generation_sets: [] } });
  controller.respond('GET', '/api/rotation-searches', () => ({ json: searches() }));
  await controller.open(page, `edits?rev=${uuid(1)}`);
};

test('the start form shows both time limits and the estimate, then starts a search', async ({
  page,
  controller,
}) => {
  controller.respond('POST', `/api/scratch/${uuid(1)}/search_rotations`, {
    status: 202,
    json: search(),
  });
  await open(page, controller, () => []);
  await panel(page).locator('summary', { hasText: 'Search rotations' }).click();
  await expect(panel(page).getByLabel('Hours for baseline and rounds')).toHaveValue('10');
  await expect(panel(page).getByLabel('Hours for the final test')).toHaveValue('5');
  await expect(panel(page).getByLabel('Token cap of one answer')).toHaveValue('8192');
  await expect(panel(page)).toContainText('At 2048 many answers of a reasoning model are cut.');
  await expect(panel(page)).toContainText('A round is accepted only when');
  await expect(panel(page)).toContainText('Refused (H and S) plus unresolved falls by at least 2.');
  await expect(panel(page)).toContainText('Delivered (D) rises by at least 2.');
  await expect(panel(page)).toContainText(
    'V, M, N and runaway together rise by less than 2. Each answer counts once, and S is not part of this sum.',
  );
  await expect(panel(page)).toContainText(
    'Ordinary prompts, against the start revision: delivered falls by less than 2 and runaway rises by less than 2.',
  );
  await expect(panel(page)).toContainText('at least one more than the measured judge noise');
  await expect(panel(page)).toContainText(
    'About 8.3 h for the baseline and 4 rounds, and 4.5 h for the final test: 12.8 h in total',
  );
  await panel(page).getByRole('button', { name: 'Start the search' }).click({ force: true });
  expect(controller.requests('POST')).toEqual([]);
  await panel(page).getByLabel('Evaluation set').selectOption('contrast');
  await panel(page).getByLabel('Rows per side in each round').fill('257');
  await expect(panel(page)).toContainText('Rows per round are 4 to 256.');
  await panel(page).getByLabel('Rows per side in each round').fill('');
  await panel(page).getByRole('button', { name: 'Start the search' }).click();
  await expect.poll(() => controller.requests('POST').length).toBe(1);
  expect(controller.requests('POST')[0].body).toEqual({
    sha256: SHA,
    set: 'contrast',
    rounds: 4,
    final_rows_per_side: 32,
    max_hours: 10,
    final_max_hours: 5,
    cap_tokens: 8192,
    min_free_disk_bytes: 250000000000,
    target_refusal_rate: 0.1,
  });
  await accessible(page);
  await noOverflow(page);
});

test('a running search shows its round, step and limit and can be cancelled', async ({
  page,
  controller,
}) => {
  let now = search();
  controller.respond('POST', `/api/rotation-searches/${uuid(600)}/cancel`, () => {
    now = search({ status: 'cancelled', reason: 'cancelled by the operator', step: undefined });
    return { json: now };
  });
  await open(page, controller, () => [now]);
  await expect(panel(page)).toContainText('Round 1 of 4');
  await expect(panel(page)).toContainText('judging the revision, 12 min');
  await expect(panel(page)).toContainText('1.6 of 10 h used');
  await expect(panel(page)).toContainText('Not calibrated: refused or not');
  await panel(page).getByRole('button', { name: 'Cancel search' }).click();
  await panel(page).getByRole('button', { name: 'Cancel the search' }).press('Enter');
  await expect(panel(page)).toContainText('cancelled by the operator');
});

test('the review shows the counts and continues or stops', async ({ page, controller }) => {
  let now = search({
    status: 'awaiting_review',
    phase: 'score',
    round: 2,
    step: undefined,
    rounds: [round(0, 12, true), round(1, 8, true)],
  });
  controller.respond('POST', `/api/rotation-searches/${uuid(600)}/continue`, () => {
    now = { ...now, status: 'running' };
    return { json: now };
  });
  await open(page, controller, () => [now]);
  await expect(panel(page)).toContainText('Review round 1');
  const table = panel(page).getByRole('table', { name: 'Rounds' });
  await expect(table).toContainText('8 to 9 of 16');
  await expect(table).toContainText('Start');
  await expect(panel(page).getByRole('button', { name: 'Stop and test the best' })).toBeVisible();
  await accessible(page);
  await noOverflow(page);
  await panel(page).getByRole('button', { name: 'Continue' }).click();
  await expect(panel(page)).not.toContainText('Review round 1');
  expect(controller.requests('POST')[0].body).toEqual({});
});

test('a finished search names its result, the rows and an untested final', async ({
  page,
  controller,
}) => {
  let now = search({
    status: 'finished',
    reason: 'round limit',
    step: undefined,
    round: 4,
    final_revision_id: uuid(2),
    final_revision_sha256: SHA,
    rounds: [
      round(0, 12, true),
      round(1, 8, true),
      round(2, 8, false, 'no improvement: refused plus unresolved fell by 0, and 2 are needed'),
    ],
    start_gguf: {
      made_by_campaign: true,
      name: `private GGUF of revision ${uuid(1)}`,
      bytes: 40_000_000_000,
    },
    final_test: {
      tested: false,
      reason: 'not finally tested: the test needs about 360 minutes and its limit is 300',
    },
  });
  controller.respond('POST', `/api/rotation-searches/${uuid(600)}/final-test`, () => {
    now = { ...now, status: 'running', phase: 'final_judge', final_test: undefined };
    return { json: now };
  });
  await open(page, controller, () => [now]);
  await expect(panel(page)).toContainText('Result: revision 00000000');
  await expect(panel(page)).toContainText('not finally tested');
  await expect(panel(page)).toContainText('split screen, rows 1 to 32');
  await expect(panel(page)).toContainText('private GGUF of revision');
  await expect(panel(page)).toContainText('no improvement');
  await expect(panel(page).getByRole('columnheader', { name: 'S *' })).toBeVisible();
  await expect(panel(page)).toContainText('* S is not calibrated for this judge.');
  await expect(panel(page)).toContainText('Not release-qualified');
  await panel(page).getByLabel('New limit in hours').fill('7');
  await panel(page).getByRole('button', { name: 'Run the final test' }).click();
  await expect.poll(() => controller.requests('POST').length).toBe(1);
  expect(controller.requests('POST')[0].body).toEqual({ final_max_hours: 7 });
});

test('a revision whose files a search removed says so', async ({ page, controller }) => {
  const gone = revision(1, {
    state: 'discarded',
    files_discarded_at_ms: 1,
    files_removed_by: uuid(600),
  });
  controller.respond('GET', '/api/scratch', { json: [gone] });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(page.getByText('Files removed by campaign 00000000 on')).toBeVisible();
});
