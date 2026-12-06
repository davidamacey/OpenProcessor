import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import * as nearDup from '$lib/api_nearDup';
import * as stacks from '$lib/api_libraryStacks';
import NearDupGroupModal from './NearDupGroupModal.svelte';
import type { NearDupGroupDetail, NearDupMemberView } from '$contracts/ts/curationWire';
import type { LibraryOpResponse, Stack, StackMember } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_nearDup');
vi.mock('$lib/api_libraryStacks');
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));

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
  document.body.innerHTML = '';
});

const q = (id: string) => document.querySelector(`[data-testid="${id}"]`);
const qa = (id: string) => [...document.querySelectorAll(`[data-testid="${id}"]`)];
async function settle(check: () => void): Promise<void> {
  await vi.waitFor(() => {
    flushSync();
    check();
  });
}

const member = (id: string, rep: boolean, edited = false): NearDupMemberView => ({
  member_id: id,
  is_representative: rep,
  cosine_to_rep: rep ? 1 : 0.9881,
  similarity: rep ? null : { band: 'very_similar', words: 'Very similar', percent: 96 },
  photo: {
    file_name: `${id}.JPG`,
    file_format: 'JPEG',
    width: 4032,
    height: 3024,
    size_bytes: 4_200_000,
    taken_local: '2024-06-14T18:22:05',
    edited,
  },
  thumbnail_url: `/p/images/${id}/thumbnail`,
  image_id: id,
  crop_id: null,
  class_name: null,
  in_holdout: false,
  decision: null,
});
const detail: NearDupGroupDetail = {
  group: {
    group_id: 'g1',
    purpose: 'dedup',
    size: 3,
    representative_id: 'a',
    min_edge_cosine: 0.99,
    min_cosine_to_rep: 0.98,
    has_holdout: false,
    representative_thumbnail_url: '/p/images/a/thumbnail',
  },
  members: [member('a', true), member('b', false, true), member('c', false)],
};
const stack = (top: string): Stack => ({
  group_id: 'g1',
  members: ['a', 'b', 'c'].map(
    (id, i) =>
      ({
        image_id: id,
        rank: i + 1,
        reasons: id === top ? ['Sharper faces'] : [],
      }) as StackMember,
  ),
  top_image_id: top,
  top_source: 'auto',
  reason: 'near_copy',
  reason_label: 'Near copies',
  revision: 1,
});
const op = (over: Partial<LibraryOpResponse>): LibraryOpResponse => ({
  dry_run: false,
  n_photos: 2,
  changes: {},
  op_id: 'op1',
  job_id: null,
  ...over,
});

function open(keep?: { onkept: () => void }) {
  vi.mocked(nearDup.getNearDupGroup).mockResolvedValue(detail);
  vi.mocked(stacks.getStack).mockResolvedValue(stack('b'));
  instance = mount(NearDupGroupModal, {
    target,
    props: {
      level: 'image',
      group: { group_id: 'g1', purpose: 'dedup', size: 3 },
      onclose: () => {},
      ...(keep ? { keep } : {}),
    },
  });
}

describe('the compare gallery', () => {
  it('draws one tile per member with the served facts and a similarity meter', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-member')).toHaveLength(3));
    const text = (qa('near-dup-member')[1] as HTMLElement).textContent ?? '';
    expect(text).toContain('4,032 × 3,024');
    expect(text).toContain('4.2 MB');
    expect(text).toContain('JPEG');
    expect(text).toContain('Edited');
    expect(text).toContain('Very similar');
    expect(qa('similarity-meter')).toHaveLength(2);
    expect(document.body.textContent).not.toContain('Cosine to representative');
  });

  it('uses the duplicates screen\'s plain words, not "member" or "representative"', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-member')).toHaveLength(3));
    const text = (
      document.querySelector('[data-testid="near-dup-group-modal"]') as HTMLElement
    ).textContent!;
    expect(text).toContain('Duplicate group, 3 photos');
    expect(text).toContain('Main photo');
    expect(text).not.toMatch(/member|representative/i);
    expect(document.querySelector('[role="meter"]')!.getAttribute('aria-label')).toBe(
      'Similarity to the main photo',
    );
  });

  it('puts the keep button above the cards, in the flow, and names how many go to the trash', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(q('near-dup-keep')).not.toBeNull());
    expect(q('near-dup-keep')!.textContent).toContain('move the other 2 photos to trash');
    const bar = q('near-dup-keep-bar') as HTMLElement;
    expect(bar.className).not.toContain('sticky');
    expect(
      bar.compareDocumentPosition(q('near-dup-members') as HTMLElement) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it('says "Open in workspace" in sentence case', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(q('near-dup-open-workspace')).not.toBeNull());
    expect(q('near-dup-open-workspace')!.textContent?.trim()).toBe('Open in workspace');
  });

  it('marks only the served best as the suggested keep', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-member')).toHaveLength(3));
    await settle(() =>
      expect(qa('near-dup-member').map((t) => t.hasAttribute('data-suggested'))).toEqual([
        false,
        true,
        false,
      ]),
    );
    expect(qa('near-dup-member')[1].textContent).toContain('Suggested keep');
    expect(qa('near-dup-member')[1].textContent).toContain('Sharper faces');
  });

  it('is a single radio choice that starts on the suggestion', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-keep-radio')).toHaveLength(3));
    const radios = qa('near-dup-keep-radio') as HTMLInputElement[];
    await settle(() =>
      expect(radios.map((r) => r.checked)).toEqual([false, true, false]),
    );
    new Set(radios.map((r) => r.name)).forEach((_n, _i, all) => expect(all.size).toBe(1));
    radios[2].click();
    flushSync();
    expect(radios.map((r) => r.checked)).toEqual([false, false, true]);
  });

  it('asks with the served count, then keeps the chosen photo', async () => {
    const onkept = vi.fn();
    vi.mocked(stacks.keepStackTop)
      .mockResolvedValueOnce(op({ dry_run: true, op_id: null }))
      .mockResolvedValueOnce(op({}));
    open({ onkept });
    await settle(() => expect(qa('near-dup-keep-radio')).toHaveLength(3));
    (qa('near-dup-keep-radio')[2] as HTMLInputElement).click();
    await settle(() => expect(q('near-dup-keep')).not.toBeNull());
    (q('near-dup-keep') as HTMLButtonElement).click();
    await settle(() => expect(q('near-dup-keep-confirm')).not.toBeNull());
    expect(stacks.keepStackTop).toHaveBeenCalledWith('g1', {
      dry_run: true,
      image_id: 'c',
    });
    expect(q('near-dup-keep-confirm')?.textContent).toContain('2 photos');
    expect(onkept).not.toHaveBeenCalled();
    const confirm = [...document.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Keep this, move to trash'),
    )!;
    confirm.click();
    await settle(() => expect(onkept).toHaveBeenCalled());
    expect(stacks.keepStackTop).toHaveBeenLastCalledWith('g1', {
      dry_run: false,
      image_id: 'c',
    });
  });

  it('returns focus to the keep button when the question is canceled', async () => {
    vi.mocked(stacks.keepStackTop).mockResolvedValueOnce(
      op({ dry_run: true, op_id: null }),
    );
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-keep-radio')).toHaveLength(3));
    (qa('near-dup-keep-radio')[2] as HTMLInputElement).click();
    await settle(() => expect(q('near-dup-keep')).not.toBeNull());
    (q('near-dup-keep') as HTMLButtonElement).click();
    await settle(() => expect(q('near-dup-keep-confirm')).not.toBeNull());
    const cancel = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Cancel',
    )!;
    cancel.click();
    await settle(() => expect(q('near-dup-keep-confirm')).toBeNull());
    await settle(() => expect(document.activeElement).toBe(q('near-dup-keep')));
  });

  it('offers no choice or keep button where the group cannot be resolved', async () => {
    open();
    await settle(() => expect(qa('near-dup-member')).toHaveLength(3));
    expect(qa('near-dup-keep-radio')).toHaveLength(0);
    expect(q('near-dup-keep')).toBeNull();
    expect(stacks.getStack).not.toHaveBeenCalled();
  });

  it('lays the tiles out from the --tile-size variable', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(q('near-dup-members')).not.toBeNull());
    expect((q('near-dup-members') as HTMLElement).getAttribute('style')).toContain(
      'var(--tile-size',
    );
  });
});

describe('the compare gallery polish', () => {
  it('counts the cards it shows in the title, not a list figure that disagrees', async () => {
    vi.mocked(nearDup.getNearDupGroup).mockResolvedValue(detail);
    instance = mount(NearDupGroupModal, {
      target,
      props: {
        level: 'image',
        group: { group_id: 'g1', purpose: 'dedup', size: 4 },
        onclose: () => {},
      },
    });
    await settle(() => expect(qa('near-dup-member')).toHaveLength(3));
    expect(document.querySelector('h2')?.textContent).toContain('3 photos');
    expect(document.querySelector('h2')?.textContent).not.toContain('4 members');
  });

  it('keeps the chip row at one height on every card so the meters line up', async () => {
    open({ onkept: () => {} });
    await settle(() => expect(qa('near-dup-chips')).toHaveLength(3));
    for (const row of qa('near-dup-chips')) expect(row.className).toContain('min-h-6');
  });
});
