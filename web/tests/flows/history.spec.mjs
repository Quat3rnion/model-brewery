import { test, expect } from './fixtures.mjs';
import { revision } from './mock/scratch.mjs';
import { conversion, detail, job, oldJobs, scenario, weightRead } from './mock/scenarios.mjs';

const TIME = Date.UTC(2025, 0, 1);
const SHA = 'a'.repeat(64);
const past = {
  state: 'succeeded',
  created_at: TIME,
  updated_at: TIME,
  started_at: TIME,
  finished_at: TIME,
};
/** One job that is older than 250 other ended jobs, so the snapshot does not have it. */
function bury(controller, name, ...rows) {
  controller.load(name);
  controller.seed({ jobs: [...rows, ...oldJobs(250)] });
}
const reads = (controller, test = () => true) =>
  controller.requests('GET', '/api/jobs').filter(({ search }) => test(new URLSearchParams(search)));
const main = (page) => page.getByRole('main');

test('Jobs shows the true totals and pages through each ended job', async ({
  page,
  controller,
}) => {
  controller.load('active-jobs');
  controller.seed({ jobs: oldJobs(450) });
  await controller.open(page, 'queue');
  await expect(main(page).getByRole('button', { name: 'All 453' })).toBeVisible();
  await expect(main(page).getByRole('button', { name: 'Ended 450' })).toBeVisible();
  await expect(main(page).getByText('Showing 203 of 453 jobs.')).toBeVisible();
  expect(reads(controller)).toHaveLength(0);
  const older = main(page).getByRole('button', { name: 'Show older jobs' });
  await older.focus();
  await page.keyboard.press('Enter');
  await expect(main(page).getByText('Showing 403 of 453 jobs.')).toBeVisible();
  await expect(older).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(main(page).getByText('Showing 453 of 453 jobs.')).toBeVisible();
  await expect(older).toHaveCount(0);
  // The first row that the last page added.
  await expect(page.locator('#queue-job-10000031-0000-4000-8000-000000000000')).toBeFocused();
  await expect(main(page).locator('ol.jobs > li')).toHaveCount(453);
});

test('Filters in the address find a job that is older than the snapshot', async ({
  page,
  controller,
}) => {
  const rare = detail(
    job('feed1234-0000-4000-8000-000000000000', 'compare', {
      ...past,
      state: 'failed',
      host: 'worker-b',
      input_ids: ['gguf-a', 'gguf-b'],
      error: 'The disk was full.',
    }),
  );
  bury(controller, 'active-jobs', rare);
  const rows = main(page).locator('ol.jobs > li');
  for (const query of [
    'kind=compare',
    'show=failed&host=worker-b',
    'kind=compare&q=disk',
    'q=feed12',
  ]) {
    await controller.open(page, `queue?${query}`);
    await page.reload();
    await expect(rows, query).toHaveCount(1);
    await expect(rows, query).toContainText('The disk was full.');
  }
  await expect(main(page).getByRole('button', { name: 'Failed 1 or more' })).toBeVisible();
  // The select offers a kind that only an old job has.
  await controller.open(page, 'queue');
  await main(page).getByRole('combobox', { name: 'Job kind' }).selectOption('compare');
  await expect(rows).toHaveCount(1);
  await expect(main(page).getByRole('button', { name: 'All 1', exact: true })).toBeVisible();
});

test('A text filter says that it covers only the jobs on the page', async ({
  page,
  controller,
}) => {
  bury(
    controller,
    'active-jobs',
    detail(
      job('feed1234-0000-4000-8000-000000000000', 'compare', {
        ...past,
        state: 'failed',
        error: 'The disk was full.',
      }),
    ),
  );
  await controller.open(page, 'queue?q=disk');
  await expect(
    main(page).getByText('No job that this page has read matches these filters.'),
  ).toBeVisible();
  await expect(
    main(page).getByText('The text filter covers only the 203 jobs that this page has read.', {
      exact: false,
    }),
  ).toBeVisible();
  await main(page).getByRole('button', { name: 'Show older jobs' }).click();
  await expect(main(page).locator('ol.jobs > li')).toHaveCount(1);
  await expect(main(page).getByText('The text filter covers only', { exact: false })).toHaveCount(
    0,
  );
});

test('A failed history read shows Retry and does not say that nothing matches', async ({
  page,
  controller,
}) => {
  bury(controller, 'active-jobs', detail(job('old-compare', 'compare', past)));
  controller.respond('GET', '/api/jobs', {
    status: 500,
    json: { error: 'history storage failed' },
  });
  await controller.open(page, 'queue?kind=compare');
  await expect(main(page).getByRole('alert')).toContainText('history storage failed');
  await expect(main(page).getByText('No job matches these filters.')).toHaveCount(0);
  controller.change(() =>
    controller.respond('GET', '/api/jobs', {
      json: {
        jobs: [job('old-compare', 'compare', past)],
        next_cursor: null,
        ended_jobs_total: 251,
      },
    }),
  );
  await main(page).getByRole('button', { name: 'Retry' }).click();
  await expect(main(page).locator('ol.jobs > li')).toHaveCount(1);
});

test('A job stays on the page when newer jobs push it out of the snapshot', async ({
  page,
  controller,
}) => {
  controller.load('empty');
  controller.seed({ jobs: oldJobs(200) });
  await controller.open(page, 'queue');
  await expect(main(page).locator('ol.jobs > li')).toHaveCount(200);
  controller.change((data) => {
    data.jobs.push(detail(job('newest', 'compare', { state: 'succeeded' }), {}));
  });
  await expect(main(page).getByText('Showing 201 of 201 jobs.')).toBeVisible();
});

test('The page reads the state only after a change, and a slower read keeps the rest fresh', async ({
  page,
  controller,
}) => {
  test.setTimeout(60_000);
  controller.load('results');
  await controller.open(page, 'library');
  const states = () => controller.requests('GET', '/api/state').length;
  await expect(page.getByText('Connected', { exact: true })).toBeVisible();
  await page.waitForTimeout(6000);
  const before = states();
  expect(before).toBeLessThanOrEqual(4);
  await page.waitForTimeout(5000);
  expect(states() - before).toBeLessThanOrEqual(1);
  // The feed reports a change: the next period reads it.
  controller.change((data) => {
    data.models[0].name = 'Renamed entry';
  }, 'model.updated');
  await expect(page.locator('.name').getByText('Renamed entry')).toBeVisible({ timeout: 3000 });
  await page.waitForTimeout(2000);
  // File checks are not in the feed.
  controller.silent((data) => {
    data.models[0].reason = 'The file is gone.';
    data.models[0].available = false;
  });
  await expect(page.getByText('The file is gone.').first()).toBeVisible({ timeout: 13_000 });
  expect(controller.requests('GET', '/api/events')).toHaveLength(1);
});

test('Without the change feed the page reads the state on each period', async ({
  page,
  controller,
}) => {
  controller.respond('GET', '/api/events', {
    status: 503,
    json: { error: 'event stream capacity reached' },
  });
  await controller.open(page, 'library');
  await expect
    .poll(() => controller.requests('GET', '/api/state').length, { timeout: 10_000 })
    .toBeGreaterThanOrEqual(4);
  expect(controller.requests('GET', '/api/events').length).toBeLessThanOrEqual(1);
});

// The time of a fixed piece of work, in ms: 3 on the machine that set the limit below.
const REFERENCE_WORK_MS = 3;
const fixedWork = (page) =>
  page.evaluate(() =>
    Math.min(
      ...Array.from({ length: 20 }, () => {
        const start = performance.now();
        const rows = Array.from({ length: 20_000 }, (_, i) => ({
          id: `job-${i}`,
          n: (i * 7919) % 20_011,
        }));
        JSON.stringify(rows.sort((a, b) => a.n - b.n));
        return performance.now() - start;
      }),
    ),
  );

test('With 5,000 ended jobs, a poll of the Jobs page makes no long task on a slow CPU', async ({
  page,
  controller,
}) => {
  test.setTimeout(90_000);
  controller.load('active-jobs');
  controller.seed({ jobs: oldJobs(5000) });
  await controller.open(page, 'queue');
  await expect(main(page).getByRole('button', { name: 'Ended 5,000' })).toBeVisible();
  const cdp = await page.context().newCDPSession(page);
  // A 4x throttle of the reference machine. A slower machine gets less throttle, so the limit means the same there.
  const work = await fixedWork(page);
  const rate = Math.min(4, Math.max(1, (4 * REFERENCE_WORK_MS) / work));
  await cdp.send('Emulation.setCPUThrottlingRate', { rate });
  await page.waitForTimeout(3000);
  await page.evaluate(() => {
    window.longTasks = [];
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) window.longTasks.push(Math.round(entry.duration));
    }).observe({ type: 'longtask' });
  });
  const before = controller.requests('GET', '/api/state').length;
  for (let i = 1; i <= 6; i++) {
    controller.change((data) => {
      const running = data.jobs.find((row) => row.id === 'running-job');
      running.progress = `${i * 10}%`;
      running.updated_at += 1000;
    });
    await page.waitForTimeout(1800);
  }
  const polls = controller.requests('GET', '/api/state').length - before;
  expect(polls).toBeGreaterThanOrEqual(5);
  const tasks = await page.evaluate(() => window.longTasks);
  await test.info().attach('long tasks', { body: JSON.stringify({ polls, tasks, work, rate }) });
  // The host is shared, so one poll can lose its CPU. A cost of each poll would show in each of them.
  expect(
    tasks.filter((ms) => ms > 50).length,
    `long tasks in ${polls} polls: ${tasks} (work ${work} ms, throttle ${rate})`,
  ).toBeLessThanOrEqual(1);
});

test('Convert pages through old conversions and opens a link to one', async ({
  page,
  controller,
}) => {
  controller.load('conversions');
  const jobs = [
    detail(job('old-plan', 'plan', { ...past, input_ids: ['source-a'] }), { components: {} }),
    ...oldJobs(250),
  ];
  controller.seed({
    jobs,
    conversions: Array.from({ length: 330 }, (_, i) =>
      conversion(`old-run-${String(i).padStart(3, '0')}`, {
        state: 'succeeded',
        stage: 'verify',
        created_at: TIME + i,
        updated_at: TIME + i,
        job_ids: { inspect: 'old-inspect', plan: 'old-plan' },
      }),
    ),
  });
  await controller.open(page, 'convert?run=old-run-000');
  const runs = page.getByRole('region', { name: /^Conversions/ });
  await expect(runs.getByRole('heading', { name: 'Conversions (332)' })).toBeVisible();
  const linked = page.locator('#run-old-run-000');
  await expect(linked).toBeFocused();
  // Its stage jobs are older than the snapshot. They are read on demand.
  expect(reads(controller, (q) => q.get('prefix') === 'old-plan')).toHaveLength(0);
  await linked.getByText('Components', { exact: true }).click();
  await expect(linked.getByText('reported', { exact: false }).first()).toBeVisible();
  await runs.getByRole('button', { name: 'Show 326 older' }).click();
  await runs.getByRole('button', { name: 'Read older conversions' }).click();
  await expect(runs.getByText('300 of 331 ended conversions shown.')).toBeVisible();
  await runs.getByRole('button', { name: 'Read older conversions' }).click();
  await expect(runs.getByRole('button', { name: 'Read older conversions' })).toHaveCount(0);
  await expect(runs.locator('article')).toHaveCount(332);
  await controller.open(page, 'convert?run=no-such-run');
  await expect(runs.getByText('Conversion no-such-run does not exist.')).toBeVisible();
});

test('Cancel of a conversion offers the safe choice first and cancels it', async ({
  page,
  controller,
}) => {
  controller.load('conversions');
  await controller.open(page, 'convert');
  await page.getByRole('button', { name: 'Cancel conversion active-conversion' }).click();
  const group = page.getByRole('group', { name: 'Confirm cancellation' });
  await expect(group.getByRole('button').first()).toHaveText('Keep running');
  await expect(group.getByRole('button', { name: 'Keep running' })).toBeFocused();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  await expect(page.getByText('Cancel requested')).toBeVisible();
  expect(controller.requests('POST', '/api/conversions/active-conversion/cancel')).toHaveLength(1);
});

test.describe('A job older than the snapshot works in', () => {
  const trace = (id, fields) =>
    detail(job(id, 'trace', { ...past, input_ids: ['gguf-a'], ...fields }), {
      kind: 'trace',
      schema_version: 1,
      model_id: 'gguf-a',
      model_sha256: SHA,
      lanternfish_commit: 'fixture',
      executable_sha256: SHA,
      bytes: 1,
      prompts: [{ index: 0, bytes: 1, manifest_sha256: SHA }],
    });

  test('Job details', async ({ page, controller }) => {
    bury(
      controller,
      'results',
      detail(job('old-verify', 'verify', { ...past, input_ids: ['bundle-a'] }), {
        file_verification: { status: 'passed' },
        report: { passed: true },
      }),
    );
    await controller.open(page, 'jobs/old-verify');
    await expect(
      page
        .getByRole('region', { name: 'Result' })
        .getByRole('heading', { name: 'File verification' }),
    ).toBeVisible();
    await expect(page).toHaveTitle(/old-verify/);
  });

  test('Trace: a link and the list', async ({ page, controller }) => {
    bury(
      controller,
      'results',
      trace('old-trace-a'),
      ...Array.from({ length: 60 }, (_, i) =>
        trace(`old-trace-${i}`, { created_at: TIME + 1000 + i }),
      ),
    );
    await controller.open(page, 'trace?job=old-trace-a');
    await expect(page.getByRole('heading', { name: 'Trace old-trac' })).toBeVisible();
    await expect(page.getByText('is not in the list of runs')).toHaveCount(0);
    const runs = page.getByRole('region', { name: 'Trace runs' });
    await expect(runs.getByText('50 newest')).toBeVisible();
    for (const count of [40, 60, 61]) {
      await runs.getByRole('button', { name: 'Show older traces' }).click();
      await expect(runs.locator('tbody tr')).toHaveCount(count);
    }
    await expect(runs.getByRole('button', { name: 'Show older traces' })).toHaveCount(0);
    await controller.open(page, 'trace?job=no-such-trace');
    await expect(page.getByText('is not in the list of runs')).toBeVisible();
  });

  test('Evaluate: the report of a bundle and the recent list', async ({ page, controller }) => {
    bury(
      controller,
      'empty',
      detail(job('old-verify', 'verify', { ...past, input_ids: ['bundle-a'] }), {
        file_verification: { status: 'passed' },
        report: { passed: true },
      }),
      detail(job('old-generate', 'generate', { ...past, input_ids: ['bundle-a'] }), {
        text: 'Old answer.',
      }),
    );
    controller.change((data) => {
      const base = scenario('live-shaped');
      data.models = base.models;
      data.hosts = base.hosts;
      data.eligibility = base.eligibility;
    });
    await controller.open(page, 'evaluate');
    await expect(
      page.getByRole('link', { name: 'File verification job for Fixture bundle' }),
    ).toHaveAttribute('href', '#/jobs/old-verify');
    await expect(
      page
        .getByRole('row', { name: /Fixture bundle/ })
        .getByRole('cell')
        .first(),
    ).toContainText('Files verified');
    await page.getByRole('button', { name: /^Show result: Generat/ }).click();
    await expect(page.getByText('Old answer.')).toBeVisible();
  });

  test('Benchmarks: the scorecard pickers', async ({ page, controller }) => {
    bury(
      controller,
      'active-jobs',
      detail(
        job('old-benchmark', 'benchmark', {
          ...past,
          options: { benchmark_target: 'fixture-endpoint', benchmarks: ['smoke'] },
        }),
        {},
      ),
      detail(job('old-gsm', 'evaluate', { ...past, input_ids: ['bundle-a'] }), {}),
    );
    await controller.open(page, 'benchmarks');
    await expect(
      page
        .getByRole('group', { name: 'Benchmark jobs' })
        .getByRole('checkbox', { name: /old-benchmark/ }),
    ).toBeVisible();
    await expect(
      page
        .getByRole('group', { name: /GSM8K evaluations/ })
        .getByRole('checkbox', { name: /old-gsm/ }),
    ).toBeVisible();
  });

  test('Abliteration', async ({ page, controller }) => {
    bury(controller, 'results', detail(job('old-heretic', 'heretic', past), {}));
    await controller.open(page, 'abliteration?job=old-heretic');
    await expect(
      page.getByRole('region', { name: 'Runs' }).getByRole('link', { name: /old-heretic/ }),
    ).toHaveAttribute('aria-current', 'true');
  });

  test('Library and pickers: the preset of an entry', async ({ page, controller }) => {
    bury(
      controller,
      'results',
      detail(job('old-output', 'convert', { ...past, options: { preset: 'Q5_K_M' } }), {}),
    );
    controller.change((data) => {
      data.models.find((m) => m.id === 'gguf-a').job_id = 'old-output';
    });
    await controller.open(page, 'library');
    await expect(page.locator('.name').getByText('Fixture GGUF · Q5_K_M')).toBeVisible();
    await page.getByRole('link', { name: 'Transfers', exact: true }).click();
    await expect(main(page).getByText('Fixture GGUF · Q5_K_M').first()).toBeVisible();
    expect(reads(controller, (q) => q.get('prefix') === 'old-output')).toHaveLength(1);
  });

  test('Weights: a saved tensor list and a proposal that is already applied', async ({
    page,
    controller,
  }) => {
    const source = scenario('weight-reads').models.find((m) => m.id === 'gguf-a');
    const read = weightRead(
      'old-inventory',
      {
        kind: 'weight_inspect',
        host: source.host,
        input_ids: [source.id],
        options: { mode: 'inventory', offset: 0, limit: 128 },
      },
      source,
    );
    bury(
      controller,
      'weight-reads',
      { ...read, ...past, options: read.options },
      detail(job('old-proposal', 'weight_propose', { ...past, input_ids: [source.id] }), {}),
      detail(
        job('old-apply', 'weight_apply', {
          ...past,
          input_ids: [source.id],
          options: { proposal_job_id: 'old-proposal' },
        }),
        {},
      ),
    );
    await controller.open(page, 'weights?source=gguf-a');
    const review = page.getByRole('region', { name: 'Review and apply' });
    await expect(review.getByRole('radio', { name: /old-proposal/ })).toBeVisible();
    await expect(review.getByText('Applied', { exact: true })).toBeVisible();
    await expect(page.getByText('blk.0.ffn_down.weight').first()).toBeVisible();
  });

  test('GGUF profiles: a saved report of the source', async ({ page, controller }) => {
    const source = scenario('weight-reads').models.find((m) => m.id === 'gguf-a');
    const read = weightRead(
      'old-inventory',
      {
        kind: 'weight_inspect',
        host: source.host,
        input_ids: [source.id],
        options: { mode: 'inventory', offset: 0, limit: 128 },
      },
      source,
    );
    bury(controller, 'weight-reads', { ...read, ...past });
    await controller.open(page, 'profiles?format=gguf');
    await page.getByRole('combobox', { name: 'Source model' }).click();
    await page.getByRole('option', { name: /^Fixture GGUF GGUF/ }).click();
    await expect(page.getByRole('button', { name: 'Read next tensors' })).toBeVisible();
  });

  test('Edits: the trace pickers, the private GGUF and the spectra of a revision', async ({
    page,
    controller,
  }) => {
    const rev = revision(1);
    bury(
      controller,
      'results',
      trace('old-trace-a'),
      detail(job('old-gguf', 'scratch_gguf', { ...past, input_ids: [rev.id] }), {}),
      detail(
        job('old-spectra', 'weight_spectra', { ...past, input_ids: [rev.id, 'source-a'] }),
        {},
      ),
    );
    controller.respond('GET', '/api/scratch', { json: [rev] });
    await controller.open(page, `edits?rev=${rev.id}`);
    await expect(
      page.getByRole('combobox', { name: 'Trace A' }).getByRole('option', { name: /old-trac/ }),
    ).toHaveCount(1);
    await expect(page.getByText('Private GGUF: succeeded')).toBeVisible();
    await expect(
      page
        .getByRole('region', { name: 'Weight health' })
        .getByRole('link', { name: 'old-spectra' }),
    ).toBeVisible();
  });

  test('Convert: the source evidence and the layers of a recipe', async ({ page, controller }) => {
    const source = scenario('weight-reads').models.find((m) => m.id === 'source-a');
    const read = weightRead(
      'old-inventory',
      {
        kind: 'weight_inspect',
        host: source.host,
        input_ids: [source.id],
        options: { mode: 'inventory', offset: 0, limit: 128 },
      },
      source,
    );
    bury(
      controller,
      'weight-reads',
      { ...read, ...past },
      detail(job('old-plan', 'plan', { ...past, input_ids: [source.id] }), {
        inputs: [{ id: source.id, kind: 'hf', sha256: SHA, bundle_sha256: SHA }],
        components: { vision: { source: 'none' } },
      }),
    );
    await controller.open(page, 'convert?format=recipe&output=gguf');
    await page.locator('#recipe-source').click();
    await page.getByRole('option', { name: /^Fixture checkpoint/ }).click();
    await expect(page.getByLabel('Layer 0 type')).toBeVisible();
    await controller.open(page, 'convert?model=source-a&profile=v2');
    await page.reload();
    await expect(page.getByRole('link', { name: 'Job evidence: Vision tower' })).toHaveAttribute(
      'href',
      '#/jobs/old-plan',
    );
  });

  test('Agent: the jobs of an old session', async ({ page, controller }) => {
    bury(controller, 'results', trace('old-agent-job'));
    const session = {
      id: 'one',
      goal: 'Goal',
      model_id: 'gguf-a',
      status: 'completed',
      message: null,
      steps: 1,
      tokens: 1,
      provider: 'p',
      job_ids: ['old-agent-job'],
      scratch_ids: [],
      created_at_ms: 1,
      updated_at_ms: 1,
      entries: [],
    };
    controller.respond('GET', '/api/agent/sessions', { json: [session] });
    controller.respond('GET', '/api/agent/sessions/one', { json: session });
    await controller.open(page, 'agent?session=one');
    await expect(page.getByRole('listitem').filter({ hasText: /trace.*old-agen/i })).toContainText(
      'Finished',
    );
  });
});
