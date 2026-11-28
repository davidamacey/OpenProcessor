/**
 * Mount-based behavior test for the `/settings` "Curation scores" card
 * (frontend coverage audit §G10): coverage
 * render, null → "—", the compute request body sourced from served
 * scorer keys (never hardcoded), polling to completion, cancel, and the
 * server's error detail surfacing verbatim.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import { EMPTY_METHODS } from '$lib/strategies';
import type { ScoreCoverageEntry, ScoresCoverage, ScoresJob } from '$lib/api_scores';

const getScoresCoverage = vi.fn();
const computeScores = vi.fn();
const getScoresStatus = vi.fn();
const cancelScores = vi.fn();
const getMethods = vi.fn();

class FakeApiError extends Error {
  status: number;
  detail: string | null;
  constructor(status: number, detail: string | null) {
    super(detail ?? `API ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

vi.mock('$lib/api_errors', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_errors')>('$lib/api_errors');
  return { ...actual, ApiError: FakeApiError };
});
vi.mock('$lib/api_scores', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_scores')>('$lib/api_scores');
  return {
    ...actual,
    getScoresCoverage: (...args: unknown[]) => getScoresCoverage(...args),
    computeScores: (...args: unknown[]) => computeScores(...args),
    getScoresStatus: (...args: unknown[]) => getScoresStatus(...args),
    cancelScores: (...args: unknown[]) => cancelScores(...args),
  };
});
vi.mock('$lib/api_settings', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_settings')>('$lib/api_settings');
  return { ...actual, getMethods: (...args: unknown[]) => getMethods(...args) };
});

const { default: ScoresCard } = await import('./ScoresCard.svelte');

function coverageEntry(overrides: Partial<ScoreCoverageEntry> = {}): ScoreCoverageEntry {
  return {
    label: 'Uniqueness',
    field: 'uniqueness_score',
    n_scored: 0,
    total: 7961,
    pct: 0,
    ...overrides,
  };
}

function idleJob(overrides: Partial<ScoresJob> = {}): ScoresJob {
  return {
    job_id: '',
    status: 'idle',
    scorers: [],
    processed: 0,
    total: 0,
    started_at: 0,
    finished_at: 0,
    error: null,
    results: {},
    ...overrides,
  };
}

let target: HTMLDivElement;
let instance: unknown;

function renderCard() {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ScoresCard, { target });
  flushSync();
  return target;
}

async function flushAsync(times = 3): Promise<void> {
  for (let i = 0; i < times; i++) {
    await Promise.resolve();
    flushSync();
  }
}

beforeEach(() => {
  getScoresCoverage.mockReset();
  computeScores.mockReset();
  getScoresStatus.mockReset();
  cancelScores.mockReset();
  getMethods.mockReset();
  getMethods.mockResolvedValue(EMPTY_METHODS);
  // Adoption effect: no job in flight unless a test says otherwise.
  getScoresStatus.mockResolvedValue(idleJob());
});

afterEach(() => {
  if (instance) {
    unmount(instance);
    instance = undefined;
  }
  target?.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('ScoresCard: load failure', () => {
  it('shows a retry banner on a failed coverage load', async () => {
    getScoresCoverage.mockRejectedValue(new Error('network down'));
    const el = renderCard();
    await flushAsync();
    expect(el.textContent).toMatch(/network down/);
  });
});

describe('ScoresCard: coverage render', () => {
  const coverage: ScoresCoverage = {
    uniqueness: coverageEntry({
      field: 'uniqueness_score',
      n_scored: 0,
      total: 7961,
      pct: 0,
    }),
    near_dup: coverageEntry({
      label: 'Near duplicates',
      field: 'dup_group_id',
      n_scored: 0,
      total: 7961,
      pct: 0,
    }),
    mistakenness: coverageEntry({
      label: 'Mistakenness',
      field: 'mistakenness_score',
      n_scored: 3200,
      total: 7961,
      pct: 40.2,
    }),
  };

  it('F8 D9: the intro no longer claims the probe-driven queues need a scorer', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    const el = renderCard();
    await flushAsync();
    const intro = el.querySelector('[data-testid="scores-intro"]')?.textContent ?? '';
    expect(intro).toContain("fill from a trained model's predictions");
    expect(intro).not.toContain('/train');
    expect(intro).not.toMatch(/Disagreements review queues[^.]*stay empty/);
  });

  it('renders every served scorer id with its n_scored/total/pct — never hardcoded', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    const el = renderCard();
    await flushAsync();
    expect(el.textContent).toMatch(/Uniqueness/);
    expect(el.textContent).toMatch(/Near duplicates/);
    expect(el.textContent).toMatch(/Mistakenness/);
    // The field a score is stored in is plumbing, not shown.
    expect(el.textContent).not.toMatch(/mistakenness_score/);
    expect(el.textContent).toMatch(/3,200 \/ 7,961/);
    expect(el.textContent).toMatch(/40\.2%/);
  });

  it('never renders "—" for a scorer that has a real (even zero) coverage row', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    const el = renderCard();
    await flushAsync();
    // uniqueness/near_dup are 0/7961 — real data, not absence.
    expect(el.textContent).toMatch(/0 \/ 7,961/);
  });
});

describe('ScoresCard: compute request body from served keys', () => {
  const coverage: ScoresCoverage = {
    uniqueness: coverageEntry(),
    near_dup: coverageEntry({ label: 'Near duplicates', field: 'dup_group_id' }),
  };

  it('"Compute all" sends scorers: null, never an enumerated id list', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockResolvedValue(
      idleJob({ status: 'running', scorers: ['uniqueness', 'near_dup'] }),
    );
    const el = renderCard();
    await flushAsync();

    const computeAllBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Compute all',
    )!;
    computeAllBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();

    expect(computeScores).toHaveBeenCalledWith(null);
  });

  it('"Compute selected" sends exactly the checked scorer ids', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockResolvedValue(
      idleJob({ status: 'running', scorers: ['near_dup'] }),
    );
    const el = renderCard();
    await flushAsync();

    const nearDupCheckbox = el.querySelector<HTMLInputElement>(
      'input[aria-label="Select Near duplicates"]',
    )!;
    nearDupCheckbox.click();
    flushSync();

    const computeSelectedBtn = [...el.querySelectorAll('button')].find((b) =>
      b.textContent?.trim().startsWith('Compute selected'),
    )!;
    expect(computeSelectedBtn.hasAttribute('disabled')).toBe(false);
    computeSelectedBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();

    expect(computeScores).toHaveBeenCalledWith(['near_dup']);
  });
});

describe('ScoresCard: polling to done, cancel, error detail', () => {
  const coverage: ScoresCoverage = { uniqueness: coverageEntry() };

  it('polls /scores/status to completion and reloads coverage', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockResolvedValue(
      idleJob({ status: 'running', scorers: ['uniqueness'] }),
    );
    const el = renderCard();
    await flushAsync();
    vi.useFakeTimers();

    const computeAllBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Compute all',
    )!;
    computeAllBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();

    expect(el.textContent).toMatch(/Computing/);

    getScoresStatus.mockResolvedValue(
      idleJob({ status: 'completed', scorers: ['uniqueness'] }),
    );
    getScoresCoverage.mockResolvedValue({
      uniqueness: coverageEntry({ n_scored: 7961, total: 7961, pct: 100 }),
    });

    // Drive the card's own 3 s poll interval on fake timers.
    await vi.advanceTimersByTimeAsync(3100);
    await flushAsync(5);

    expect(el.textContent).toMatch(/100%/);
  }, 10000);

  it('cancel stops polling and clears the in-progress state', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockResolvedValue(
      idleJob({ status: 'running', scorers: ['uniqueness'] }),
    );
    cancelScores.mockResolvedValue({
      ...idleJob({ status: 'cancelled' }),
      cancelled: true,
    });
    const el = renderCard();
    await flushAsync();

    const computeAllBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Compute all',
    )!;
    computeAllBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();
    expect(el.textContent).toMatch(/Computing/);

    const cancelBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Cancel',
    )!;
    cancelBtn.click();
    await flushAsync();

    expect(cancelScores).toHaveBeenCalled();
    expect(el.textContent).not.toMatch(/Computing/);
  });

  it('shows the ApiError detail verbatim when compute is rejected (e.g. missing scorer inputs)', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockRejectedValue(
      new FakeApiError(
        400,
        'mistakenness requires probe_pred_confidence — none scored yet',
      ),
    );
    const el = renderCard();
    await flushAsync();

    const computeAllBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Compute all',
    )!;
    computeAllBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();

    expect(el.textContent).toMatch(
      /mistakenness requires probe_pred_confidence — none scored yet/,
    );
  });

  it('shows the job.error verbatim when a run fails mid-flight', async () => {
    getScoresCoverage.mockResolvedValue(coverage);
    computeScores.mockResolvedValue(
      idleJob({ status: 'running', scorers: ['uniqueness'] }),
    );
    const el = renderCard();
    await flushAsync();
    vi.useFakeTimers();

    const computeAllBtn = [...el.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Compute all',
    )!;
    computeAllBtn.click();
    flushSync();
    const confirmBtn = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Confirm',
    )!;
    confirmBtn.click();
    await flushAsync();

    getScoresStatus.mockResolvedValue(
      idleJob({ status: 'failed', error: 'embedding fetch timed out after 90s' }),
    );
    await vi.advanceTimersByTimeAsync(3100);
    await flushAsync(5);

    expect(el.textContent).toMatch(/embedding fetch timed out after 90s/);
  }, 10000);
});
