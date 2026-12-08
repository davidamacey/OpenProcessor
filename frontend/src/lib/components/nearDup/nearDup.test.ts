import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { ApiError } from '$lib/api_errors';
import * as api from '$lib/api_nearDup';
import { createNearDupDecisionsController } from '$lib/nearDup/nearDupDecisionsController.svelte';
import { createNearDupPageController } from '$lib/nearDup/nearDupPageController.svelte';
import { stubSentinels } from '$lib/test/sentinel';
import NearDupDecisionsPanel from './NearDupDecisionsPanel.svelte';
import NearDupLeakGroupsTable from './NearDupLeakGroupsTable.svelte';
import NearDupGroupModal from './NearDupGroupModal.svelte';
import NearDupRunsTable from './NearDupRunsTable.svelte';
import NearDupRunsPanel from './NearDupRunsPanel.svelte';
import type {
  NearDupGroupSummary,
  NearDupMemberView,
  NearDupRunView,
  NearDupStatus,
} from '$contracts/ts/curationWire';

vi.mock('$lib/api_nearDup');

const sentinels = stubSentinels();

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

beforeEach(() => {
  vi.resetAllMocks();
  target = document.createElement('div');
  document.body.appendChild(target);
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target.remove();
});

const DECISION = {
  id: 'd1',
  level: 'image' as const,
  a_id: 'a',
  b_id: 'b',
  decision: 'different' as const,
  decided_by: 'me',
  decided_at: '2026-01-01T00:00:00Z',
  a_thumbnail_url: '/p/images/a/thumbnail',
  b_thumbnail_url: '/p/images/b/thumbnail',
};
const q = (id: string) => target.querySelector(`[data-testid="${id}"]`);
const qa = (id: string) => [...target.querySelectorAll(`[data-testid="${id}"]`)];
async function settle(check: () => void): Promise<void> {
  await vi.waitFor(() => {
    flushSync();
    check();
  });
}

const run = (over: Partial<NearDupRunView> = {}): NearDupRunView => ({
  id: 'r1',
  level: 'image',
  mode: 'full',
  status: 'current',
  space: 's',
  algorithm_version: 'nd-1',
  profile_revision: 1,
  params: {},
  members_scored: 100,
  grouped_members: 40,
  dedup_groups: 12,
  leak_groups: 5,
  largest_group: 9,
  oversized_split: 0,
  holdout_absorbed: 2,
  started_at: '2026-01-01T00:00:00Z',
  finished_at: '2026-01-01T00:05:00Z',
  ...over,
});
const group = (
  id: string,
  over: Partial<NearDupGroupSummary> = {},
): NearDupGroupSummary => ({
  group_id: id,
  purpose: 'dedup',
  size: 4,
  representative_id: `img-${id}`,
  min_edge_cosine: 0.991,
  representative_thumbnail_url: `/curation/projects/p/images/img-${id}/thumbnail`,
  min_cosine_to_rep: 0.982,
  has_holdout: false,
  ...over,
});

describe('NearDupRunsPanel', () => {
  const status: NearDupStatus = {
    profile: { name: 'default', revision: 2 },
    levels: [
      {
        level: 'image',
        current_run: run(),
        pending_count: 7,
        stale_reasons: ['pending'],
      },
      { level: 'item', current_run: null, pending_count: 0, stale_reasons: ['no_run'] },
    ],
  };

  it('shows the served stale reasons and an empty level, and starts a full rebuild', async () => {
    vi.mocked(api.getNearDupStatus).mockResolvedValue(status);
    vi.mocked(api.listNearDupRuns).mockResolvedValue({ items: [] });
    vi.mocked(api.startNearDupRun).mockRejectedValue(
      new ApiError(409, '/x', {
        detail: { error: 'no_image_run', message: 'Build the image level first.' },
      }),
    );
    const ctl = createNearDupPageController();
    await ctl.loadOverview();
    instance = mount(NearDupRunsPanel, { target, props: { ctl } });
    flushSync();
    expect(q('near-dup-stale-image')?.textContent).toContain('not yet grouped (7)');
    expect(q('near-dup-no-run-item')).not.toBeNull();
    expect(q('near-dup-stale-item')?.textContent).toContain('never been built');
    expect(q('near-dup-run-full-item')?.textContent?.trim()).toBe('Build');
    expect(q('near-dup-run-full-image')?.textContent?.trim()).toBe('Full rebuild');
    // The quick "group new items" run is the Gallery's; this panel only rebuilds.
    expect(q('near-dup-run-incremental-image')).toBeNull();

    (q('near-dup-run-full-image') as HTMLButtonElement).click();
    await settle(() =>
      expect(q('near-dup-run-error')?.textContent).toContain('Build the image'),
    );
    expect(api.startNearDupRun).toHaveBeenCalledWith(
      { level: 'image', mode: 'full' },
      expect.anything(),
    );
    ctl.dispose();
  });
});

describe('NearDupRunsTable', () => {
  it('lists the runs, or says there are none', () => {
    instance = mount(NearDupRunsTable, {
      target,
      props: { runs: [run(), run({ id: 'r2' })] },
    });
    flushSync();
    expect(qa('near-dup-run-row')).toHaveLength(2);
    unmount(instance);
    instance = mount(NearDupRunsTable, { target, props: { runs: [] } });
    flushSync();
    expect(q('near-dup-runs-empty')).not.toBeNull();
  });
});

describe('NearDupDecisionsPanel', () => {
  it('shows a placeholder for a member the library no longer holds, never a url from its id', async () => {
    vi.mocked(api.listNearDupDecisions).mockResolvedValue({
      items: [
        {
          id: 'd2',
          level: 'item',
          a_id: 'gone-a',
          b_id: 'kept-b',
          decision: 'same',
          decided_by: 'me',
          decided_at: '2026-01-01T00:00:00Z',
          a_thumbnail_url: null,
          b_thumbnail_url: '/p/crops/kept-b/thumbnail?c=aaaaaaaaaaaa',
        },
      ],
      next_cursor: null,
    });
    const ctl = createNearDupDecisionsController();
    instance = mount(NearDupDecisionsPanel, { target, props: { ctl } });
    await ctl.load();
    await settle(() => expect(qa('near-dup-decision')).toHaveLength(1));
    expect(qa('near-dup-thumb-missing')).toHaveLength(1);
    const pictures = qa('near-dup-thumb') as HTMLImageElement[];
    expect(pictures).toHaveLength(1);
    expect(pictures[0]!.getAttribute('src')).toContain(
      '/crops/kept-b/thumbnail?c=aaaaaaaaaaaa',
    );
    ctl.dispose();
  });

  it('lists the pins with both pictures and says so when there are none', async () => {
    vi.mocked(api.listNearDupDecisions).mockResolvedValue({
      items: [
        {
          id: 'd1',
          level: 'image',
          a_id: 'a',
          b_id: 'b',
          decision: 'different',
          decided_by: 'me',
          decided_at: '2026-01-01T00:00:00Z',
          a_thumbnail_url: '/p/images/a/thumbnail',
          b_thumbnail_url: '/p/images/b/thumbnail',
        },
      ],
      next_cursor: null,
    });
    const ctl = createNearDupDecisionsController();
    instance = mount(NearDupDecisionsPanel, { target, props: { ctl } });
    await ctl.load();
    await settle(() => expect(qa('near-dup-decision')).toHaveLength(1));
    expect(qa('near-dup-thumb')).toHaveLength(2);
    expect(qa('near-dup-thumb-missing')).toHaveLength(0);
    expect(target.textContent).toContain('Not a duplicate');
    vi.mocked(api.listNearDupDecisions).mockResolvedValue({
      items: [],
      next_cursor: null,
    });
    vi.mocked(api.undecideNearDup).mockResolvedValue();
    (q('near-dup-decision-undo') as HTMLButtonElement).click();
    await settle(() => expect(q('near-dup-decisions-empty')).not.toBeNull());
    expect(api.undecideNearDup).toHaveBeenCalledWith('d1', expect.anything());
    ctl.dispose();
  });
});

describe('NearDupDecisionsPanel paging', () => {
  it('reads the next pins by itself, once at a time, with nothing to press', async () => {
    let release: (v: unknown) => void = () => {};
    vi.mocked(api.listNearDupDecisions)
      .mockResolvedValueOnce({ items: [DECISION], next_cursor: 'c2' })
      .mockImplementationOnce(() => new Promise((r) => (release = r)) as never);
    const ctl = createNearDupDecisionsController();
    instance = mount(NearDupDecisionsPanel, { target, props: { ctl } });
    await ctl.load();
    await settle(() => expect(qa('near-dup-decision')).toHaveLength(1));
    expect(q('near-dup-decisions-more')?.querySelector('button')).toBeNull();
    sentinels.enter();
    sentinels.enter();
    expect(api.listNearDupDecisions).toHaveBeenCalledTimes(2);
    release({ items: [{ ...DECISION, id: 'd2' }], next_cursor: null });
    await settle(() => expect(qa('near-dup-decision')).toHaveLength(2));
    expect(q('near-dup-decisions-more')).toBeNull();
    ctl.dispose();
  });
});

describe('NearDupLeakGroupsTable', () => {
  async function render() {
    const ctl = createNearDupPageController();
    instance = mount(NearDupLeakGroupsTable, { target, props: { ctl } });
    await ctl.showGroups('item', 'leak');
    flushSync();
    return ctl;
  }

  it('lists each group with its figures and links it to Detections on its near_dup scope', async () => {
    vi.mocked(api.listNearDupGroups).mockResolvedValue({
      items: [group('a', { has_holdout: true, purpose: 'leak' })],
      next_cursor: null,
      empty_reason: null,
      empty_title: null,
    });
    const ctl = await render();
    await settle(() => expect(qa('near-dup-group-workspace')).toHaveLength(1));
    expect(target.textContent).toContain('0.991');
    expect(target.textContent).toContain('Yes');
    const href = q('near-dup-group-workspace')!.getAttribute('href')!;
    const params = new URLSearchParams(href.split('?')[1]);
    expect(params.get('view')).toBe('detections');
    expect(params.get('scope')).toBe('near_dup:a');
    expect(vi.mocked(api.listNearDupGroups).mock.calls[0]![0]).toMatchObject({
      level: 'item',
      purpose: 'leak',
    });
    ctl.dispose();
  });

  it('names a group by its size, keeps the id behind a copy button and sizes the link as a button', async () => {
    vi.mocked(api.listNearDupGroups).mockResolvedValue({
      items: [group('11111111-1111-1111-1111-111111111111', { size: 4 })],
      next_cursor: null,
      empty_reason: null,
      empty_title: null,
    });
    const ctl = await render();
    await settle(() => expect(qa('near-dup-group-workspace')).toHaveLength(1));
    expect(target.textContent).toContain('Group of 4');
    expect(target.textContent).not.toContain('11111111-1111');
    expect(qa('copy-id-open')).toHaveLength(1);
    expect(q('near-dup-group-workspace')!.classList.contains('btn-sm')).toBe(true);
    ctl.dispose();
  });

  it('reads the next groups by itself, once at a time, and keeps the rows when a page fails', async () => {
    let release: (v: unknown) => void = () => {};
    vi.mocked(api.listNearDupGroups)
      .mockResolvedValueOnce({
        items: [group('a')],
        next_cursor: 'c2',
        empty_reason: null,
        empty_title: null,
      })
      .mockImplementationOnce(() => new Promise((r) => (release = r)) as never);
    const ctl = await render();
    await settle(() => expect(qa('near-dup-group-workspace')).toHaveLength(1));
    expect(q('near-dup-groups-more')?.querySelector('button')).toBeNull();
    sentinels.enter();
    sentinels.enter();
    expect(api.listNearDupGroups).toHaveBeenCalledTimes(2);
    release({
      items: [group('b')],
      next_cursor: 'c3',
      empty_reason: null,
      empty_title: null,
    });
    await settle(() => expect(qa('near-dup-group-workspace')).toHaveLength(2));
    vi.mocked(api.listNearDupGroups).mockRejectedValueOnce(
      new ApiError(500, '/x', { detail: 'store down' }),
    );
    sentinels.enter();
    await settle(() =>
      expect(q('near-dup-groups-more')?.textContent).toContain('store down'),
    );
    expect(qa('near-dup-group-workspace')).toHaveLength(2);
    ctl.dispose();
  });

  it('shows the served reason when the level has no groups', async () => {
    vi.mocked(api.listNearDupGroups).mockResolvedValue({
      items: [],
      next_cursor: null,
      empty_reason: '0 leak groups at cosine 0.98 among 91 items',
      empty_title: null,
    });
    const ctl = await render();
    await settle(() => expect(q('near-dup-groups-empty')).not.toBeNull());
    expect(q('near-dup-groups-empty')?.textContent).toContain(
      '0 leak groups at cosine 0.98 among 91 items',
    );
    ctl.dispose();
  });

  it('shows the served error with a retry', async () => {
    vi.mocked(api.listNearDupGroups).mockRejectedValue(
      new ApiError(500, '/x', { detail: 'store down' }),
    );
    const ctl = await render();
    await settle(() =>
      expect(q('near-dup-groups-error')?.textContent).toContain('store down'),
    );
    ctl.dispose();
  });
});

describe('NearDupGroupModal', () => {
  const member = (
    id: string,
    rep: boolean,
    decision: NearDupMemberView['decision'] = null,
  ) => ({
    member_id: id,
    is_representative: rep,
    cosine_to_rep: rep ? 1 : 0.99,
    similarity: null,
    photo: null,
    thumbnail_url: `/curation/projects/p/images/${id}/thumbnail`,
    image_id: id,
    crop_id: null,
    class_name: id === 'b' ? 'van' : null,
    in_holdout: id === 'b',
    decision,
  });
  const detail = (pin: NearDupMemberView['decision'] = null) => ({
    group: group('g1'),
    members: [member('a', true), member('b', false, pin)],
  });

  it('pins a member apart from the representative, offers undo, and takes it back', async () => {
    vi.mocked(api.getNearDupGroup).mockResolvedValue(detail());
    vi.mocked(api.decideNearDup).mockResolvedValue({
      id: 'd1',
      level: 'image',
      a_id: 'a',
      b_id: 'b',
      decision: 'different',
      decided_by: 'me',
      decided_at: '',
      a_thumbnail_url: null,
      b_thumbnail_url: null,
    });
    vi.mocked(api.undecideNearDup).mockResolvedValue();
    const ondecided = vi.fn();
    instance = mount(NearDupGroupModal, {
      target,
      props: { level: 'image', group: group('g1'), onclose: () => {}, ondecided },
    });
    await settle(() => expect(qa('near-dup-member')).toHaveLength(2));
    expect(qa('near-dup-different')).toHaveLength(1);
    expect(target.textContent).toContain('van');
    expect(target.textContent).toContain('In test holdout');

    vi.mocked(api.getNearDupGroup).mockResolvedValue(
      detail({ id: 'd1', kind: 'different' }),
    );
    (q('near-dup-different') as HTMLButtonElement).click();
    await settle(() => expect(q('near-dup-undo')).not.toBeNull());
    expect(api.decideNearDup).toHaveBeenCalledWith({
      level: 'image',
      a_id: 'a',
      b_id: 'b',
      decision: 'different',
    });
    expect(q('near-dup-decided-note')?.textContent).toContain('1 decision saved');
    expect(ondecided).toHaveBeenCalledTimes(1);

    vi.mocked(api.getNearDupGroup).mockResolvedValue(detail());
    (q('near-dup-undo') as HTMLButtonElement).click();
    await settle(() => expect(q('near-dup-different')).not.toBeNull());
    expect(api.undecideNearDup).toHaveBeenCalledWith('d1');
    expect(q('near-dup-decided-note')).toBeNull();
    expect(ondecided).toHaveBeenCalledTimes(2);
  });

  it('offers undo for a pin served from an earlier visit', async () => {
    vi.mocked(api.getNearDupGroup).mockResolvedValue(detail({ id: 'old', kind: 'same' }));
    instance = mount(NearDupGroupModal, {
      target,
      props: {
        level: 'image',
        group: group('g1'),
        onclose: () => {},
        ondecided: () => {},
      },
    });
    await settle(() => expect(q('near-dup-undo')).not.toBeNull());
    expect(q('near-dup-undo')?.textContent).toContain('keep together');
  });

  it('shows the served error when the group is gone', async () => {
    vi.mocked(api.getNearDupGroup).mockRejectedValue(
      new ApiError(404, '/x', {
        detail: { error: 'group_not_found', message: 'no group' },
      }),
    );
    instance = mount(NearDupGroupModal, {
      target,
      props: {
        level: 'item',
        group: group('g1'),
        onclose: () => {},
        ondecided: () => {},
      },
    });
    await settle(() =>
      expect(q('near-dup-group-error')?.textContent).toContain('no group'),
    );
  });
});
