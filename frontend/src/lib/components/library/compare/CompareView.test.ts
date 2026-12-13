/**
 * The compare view: panes follow one viewport in synced mode and none in subject mode, the keys focus
 * a pane, switch the mode and mark the focused photo, and every pane has the stage's overlay slot.
 */
import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CompareMember } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock('$lib/api_libraryCompare', () => ({ getCompare: api.get }));

const acts = vi.hoisted(() => ({ run: vi.fn() }));
vi.mock('$lib/library/libraryActs', () => ({ runAct: acts.run }));

// OpenSeadragon draws on a canvas: each stage is a recorder of what the compare asks of it.
interface Made {
  props: Record<string, unknown>;
  calls: Array<[string, unknown]>;
}
const stages = vi.hoisted(() => ({ made: [] as Made[] }));
vi.mock('$components/library/viewer/DeepZoomStage.svelte', () => ({
  default: function Stage(anchor: unknown, props: Record<string, unknown>) {
    const rec: Made = { props, calls: [] };
    stages.made.push(rec);
    // The real stage mounts its overlay snippet in the photo's rectangle.
    (props.overlay as ((a: unknown) => void) | undefined)?.(anchor);
    return {
      show: (vp: unknown) => rec.calls.push(['show', vp]),
      showFocus: (box: unknown) => rec.calls.push(['showFocus', box]),
      focus: (box: unknown) => rec.calls.push(['focus', box]),
      current: () => ({ cx: 0.4, cy: 0.4, rel: 2 }),
    };
  },
}));
import CompareView from '$components/library/compare/CompareView.svelte';

const member = (n: number, over: Partial<CompareMember> = {}): CompareMember => ({
  image_id: `p${n}`,
  width: 4000,
  height: 3000,
  levels: [{ url: `/p${n}/preview`, width: 1600, height: 1200 }],
  focus: [
    { kind: 'face', box: [0.1 * n, 0.1, 0.1 * n + 0.1, 0.2], label: 'Sharpest face' },
    { kind: 'subject', box: [0.5, 0.5, 0.9, 0.9], label: 'Main subject: car' },
  ],
  taken: '2019-06-14T18:22:05',
  facts: [
    {
      label: 'Sharpness',
      value: `${100 + n}`,
      text: `Sharpness of the whole photo: ${100 + n}`,
    },
  ],
  redact: [],
  redact_pending: false,
  ...over,
});

const key = (k: string) => {
  window.dispatchEvent(
    new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }),
  );
  flushSync();
};
const settle = async () => {
  for (let i = 0; i < 4; i++) await Promise.resolve();
  flushSync();
};
const callsOf = (i: number) => stages.made[i]!.calls;
const panPane = (i: number, vp = { cx: 0.2, cy: 0.3, rel: 3 }) =>
  (stages.made[i]!.props.onviewport as (v: unknown, s: number) => void)(vp, 1);

async function open(count = 3, onchanged = vi.fn()) {
  api.get.mockResolvedValue({
    members: Array.from({ length: count }, (_, i) => member(i + 1)),
  });
  mountUi(CompareView, {
    imageIds: Array.from({ length: count }, (_, i) => `p${i + 1}`),
    onclose: vi.fn(),
    onchanged,
  });
  await settle();
}

beforeEach(() => {
  stages.made.length = 0;
  api.get.mockReset();
  acts.run.mockReset().mockResolvedValue(true);
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: query.includes('min-width'),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe('the panes', () => {
  it('asks for the photos in order and draws one pane for each, with its served facts', async () => {
    await open(3);
    expect(api.get).toHaveBeenCalledWith(['p1', 'p2', 'p3'], expect.anything());
    expect(document.querySelectorAll('[data-testid=compare-pane]')).toHaveLength(3);
    expect(document.body.textContent).toContain('Sharpness');
    expect(document.body.textContent).toContain('102');
  });

  it('shows the typed reason when the photos cannot be compared', async () => {
    api.get.mockRejectedValue(new Error('boom'));
    mountUi(CompareView, { imageIds: ['a', 'b'], onclose: vi.fn() });
    await settle();
    expect(document.querySelector('[data-testid=compare-failed]')).not.toBeNull();
  });

  it('gives every pane the stage overlay slot', async () => {
    await open(2);
    for (const made of stages.made) expect(typeof made.props.overlay).toBe('function');
  });

  it('draws the blur and cover each photo is served with, in its own pane only', async () => {
    api.get.mockResolvedValue({
      members: [
        member(1, {
          redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.2, 0.3] }],
        }),
        member(2, { redact_pending: true }),
        member(3),
      ],
    });
    mountUi(CompareView, { imageIds: ['p1', 'p2', 'p3'], onclose: vi.fn() });
    await settle();
    const panes = [...document.querySelectorAll('[data-testid=compare-pane]')];
    const drawn = (el: Element, id: string) =>
      el.querySelectorAll(`[data-testid=${id}]`).length;
    expect(panes.map((p) => drawn(p, 'redact-box'))).toEqual([1, 0, 0]);
    expect(panes.map((p) => drawn(p, 'redact-pending'))).toEqual([0, 1, 0]);
  });
});

describe('synced mode', () => {
  it('moves the other panes to the viewport of the pane the person moved, and not that pane', async () => {
    await open(3);
    panPane(0);
    expect(callsOf(0)).toEqual([]);
    expect(callsOf(1)).toEqual([['show', { cx: 0.2, cy: 0.3, rel: 3 }]]);
    expect(callsOf(2)).toEqual([['show', { cx: 0.2, cy: 0.3, rel: 3 }]]);
  });
});

describe('subject mode', () => {
  it('zooms each pane to its own first target and then leaves the panes alone', async () => {
    await open(3);
    key('s');
    expect(
      document
        .querySelector('[data-testid=compare-subject]')!
        .getAttribute('aria-pressed'),
    ).toBe('true');
    expect(callsOf(0)).toEqual([['showFocus', [0.1, 0.1, 0.2, 0.2]]]);
    expect(callsOf(1)).toEqual([['showFocus', [0.2, 0.1, 0.30000000000000004, 0.2]]]);
    const before = stages.made.map((m) => m.calls.length);
    panPane(0);
    expect(stages.made.map((m) => m.calls.length)).toEqual(before);
  });

  it('goes back to following when the mode is switched again', async () => {
    await open(2);
    key('s');
    key('s');
    expect(
      document
        .querySelector('[data-testid=compare-synced]')!
        .getAttribute('aria-pressed'),
    ).toBe('true');
    expect(callsOf(1).at(-1)).toEqual(['show', { cx: 0.4, cy: 0.4, rel: 2 }]);
  });
});

describe('the keys', () => {
  it('focus a pane with 1 to 4 and ignore a number past the panes', async () => {
    await open(2);
    key('2');
    const focused = () =>
      [...document.querySelectorAll('[data-testid=compare-pane]')].map((p) =>
        p.getAttribute('data-focused'),
      );
    expect(focused()).toEqual(['false', 'true']);
    key('4');
    expect(focused()).toEqual(['false', 'true']);
  });

  it('mark the focused photo with the library pick and reject acts', async () => {
    const onchanged = vi.fn();
    await open(3, onchanged);
    key('3');
    key('p');
    expect(acts.run).toHaveBeenCalledTimes(1);
    expect(acts.run.mock.calls[0]![1]).toEqual([
      { image_ids: ['p3'], filter: null, buckets: null },
    ]);
    await settle();
    key('x');
    expect(acts.run.mock.calls[1]![1]).toEqual([
      { image_ids: ['p3'], filter: null, buckets: null },
    ]);
    expect(acts.run.mock.calls[0]![0]).not.toBe(acts.run.mock.calls[1]![0]);
  });

  it('e zooms the focused pane to its next target and the others follow it in synced mode', async () => {
    await open(2);
    key('e');
    expect(callsOf(0)).toEqual([['focus', [0.1, 0.1, 0.2, 0.2]]]);
    key('e');
    expect(callsOf(0).at(-1)).toEqual(['focus', [0.5, 0.5, 0.9, 0.9]]);
  });

  it('0 fits every pane', async () => {
    await open(2);
    key('0');
    for (const made of stages.made) {
      expect(made.calls.at(-1)).toEqual(['show', { cx: 0.5, cy: 0.5, rel: 1 }]);
    }
  });
});
