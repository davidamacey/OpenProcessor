/**
 * The stack list, one stack and the culling suggestions draw each photo with the blur or cover
 * the server served for it, and cover the whole picture while its boxes are pending.
 */
import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { photoTile } from '$lib/test/fixtures/libraryWire';

const api = vi.hoisted(() => ({
  listStacks: vi.fn(),
  getStack: vi.fn(),
  getCullingSuggestions: vi.fn(),
  getCullingProfile: vi.fn(),
}));
vi.mock('$lib/api_libraryStacks', () => ({
  STACKS_PAGE_LIMIT: 60,
  SUGGESTIONS_PAGE_LIMIT: 60,
  listStacks: api.listStacks,
  getStack: api.getStack,
  getCullingSuggestions: api.getCullingSuggestions,
  getCullingProfile: api.getCullingProfile,
  breakStack: vi.fn(),
  keepStackTop: vi.fn(),
  setStackTop: vi.fn(),
  applyCulling: vi.fn(),
  putCullingProfile: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
import CullingScreen from '$components/library/stacks/CullingScreen.svelte';
import StackScreen from '$components/library/stacks/StackScreen.svelte';
import StacksScreen from '$components/library/stacks/StacksScreen.svelte';

const BLUR = { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] };
const page = { next_cursor: null, total: 2, total_capped: false, total_unknown: false };
/** One photo carrying a blur and one still waiting for its boxes. */
const served = (id: string) => [
  { ...photoTile(`${id}1`), redact: [BLUR] },
  { ...photoTile(`${id}2`), redact_pending: true },
];

laidOut();

function expectCovers(el: HTMLElement, host: string): void {
  const hosts = [...el.querySelectorAll(host)];
  expect(hosts).toHaveLength(2);
  expect(hosts[0]!.querySelector('[data-testid=redact-box]')).not.toBeNull();
  expect(hosts[0]!.querySelector('[data-testid=redact-pending]')).toBeNull();
  expect(hosts[1]!.querySelector('[data-testid=redact-pending]')).not.toBeNull();
}

describe('stacks and culling redaction', () => {
  it('draws the cover of each stack in the list', async () => {
    const [a, b] = served('s');
    api.listStacks.mockResolvedValue({
      ...page,
      stacks: [
        {
          group_id: 'g1',
          size: 2,
          top: a,
          top_source: 'auto',
          reason: 'x',
          reason_label: 'X',
        },
        {
          group_id: 'g2',
          size: 2,
          top: b,
          top_source: 'auto',
          reason: 'x',
          reason_label: 'X',
        },
      ],
    });
    const el = mountUi(StacksScreen);
    await settle();
    expectCovers(el, '[data-testid=stack-card]');
  });

  it('draws each member of one stack', async () => {
    api.getStack.mockResolvedValue({
      group_id: 'g1',
      members: served('m').map((m, i) => ({ ...m, rank: i + 1, reasons: [] })),
      top_image_id: 'm1',
      top_source: 'auto',
      reason: 'x',
      reason_label: 'X',
      revision: 1,
    });
    const el = mountUi(StackScreen, { groupId: 'g1' });
    await vi.waitFor(() => {
      flushSync();
      expect(el.querySelectorAll('[data-testid=stack-member]')).toHaveLength(2);
    });
    expectCovers(el, '[data-testid=stack-member]');
  });

  it('draws each culling suggestion', async () => {
    api.getCullingSuggestions.mockResolvedValue({
      ...page,
      counts: { pick: 0, reject: 0 },
      photos: served('c').map((p) => ({ ...p, suggest: 'pick', reasons: [] })),
    });
    api.getCullingProfile.mockResolvedValue({});
    const el = mountUi(CullingScreen);
    await vi.waitFor(() => {
      flushSync();
      expect(el.querySelectorAll('[data-testid=culling-photo]')).toHaveLength(2);
    });
    expect(el.querySelectorAll('[data-testid=redact-box]')).toHaveLength(1);
    expect(el.querySelectorAll('[data-testid=redact-pending]')).toHaveLength(1);
  });
});
