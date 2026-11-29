import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import RuleList from './RuleList.svelte';

const listAutomations = vi.fn();
const putAutomation = vi.fn();
const deleteAutomation = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  listAutomations: (...a: unknown[]) => listAutomations(...a),
  putAutomation: (...a: unknown[]) => putAutomation(...a),
  deleteAutomation: (...a: unknown[]) => deleteAutomation(...a),
  listAutomationRuns: vi.fn(),
  previewAutomation: vi.fn(),
}));
vi.mock('$lib/api_libraryCollections', () => ({
  getRuleSchema: vi.fn(),
  listAlbums: vi.fn(),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const rule = (enabled: boolean) => ({
  title: 'Receipts',
  enabled,
  trigger: { kind: 'text_read' },
  filter: { match: 'all', rules: [] },
  actions: [{ kind: 'add_to_album', action_id: 'act-1', album_id: 'a1', keyword: null }],
  rule_id: 'r1',
  revision: 2,
});
const page = (rows: unknown[]) => ({
  triggers: [
    { kind: 'ingested', label: 'When a photo is added', needs: null },
    { kind: 'text_read', label: 'When text is read', needs: null },
  ],
  actions: [
    { kind: 'add_to_album', label: 'Add to an album', needs: 'album' },
    { kind: 'archive', label: 'Archive', needs: null },
  ],
  max_actions: 10,
  next_cursor: null,
  total: rows.length,
  total_capped: false,
  total_unknown: false,
  automations: rows,
});

beforeEach(() => {
  listAutomations.mockReset();
  putAutomation.mockReset();
  deleteAutomation.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

describe('RuleList', () => {
  it('names the trigger and the actions in words and shows on or off', async () => {
    listAutomations.mockResolvedValue(page([rule(true)]));
    const el = mountUi(RuleList, {});
    await settle();
    expect(el.querySelector('[data-testid="rule-state"]')!.textContent).toBe('On');
    expect(el.querySelector('[data-testid="rule-row"]')!.textContent).toContain(
      'When text is read: Add to an album',
    );
  });

  it('turns a rule off at once and Undo writes it back on', async () => {
    listAutomations.mockResolvedValue(page([rule(true)]));
    putAutomation.mockResolvedValue(rule(false));
    const el = mountUi(RuleList, {});
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="rule-toggle"]')!.click();
    await settle();
    expect(putAutomation).toHaveBeenCalledWith(
      'r1',
      expect.objectContaining({ enabled: false }),
    );
    const toast = toastStore.toasts[0]!;
    expect(toast.text).toBe('Rule turned off');
    toast.action!.run();
    await settle();
    expect(putAutomation).toHaveBeenLastCalledWith(
      'r1',
      expect.objectContaining({ enabled: true }),
    );
  });

  it('presses the toggle once when pressed twice', async () => {
    listAutomations.mockResolvedValue(page([rule(true)]));
    putAutomation.mockReturnValue(new Promise(() => {}));
    const el = mountUi(RuleList, {});
    await settle();
    const toggle = el.querySelector<HTMLButtonElement>('[data-testid="rule-toggle"]')!;
    toggle.click();
    toggle.click();
    flushSync();
    expect(putAutomation).toHaveBeenCalledTimes(1);
  });

  it('has one New rule button in the empty state and none beside it', async () => {
    listAutomations.mockResolvedValue(page([]));
    const el = mountUi(RuleList, {});
    await settle();
    expect(el.querySelectorAll('[data-testid="rule-new"]')).toHaveLength(1);
    expect(el.querySelector('[data-testid="empty-state"]')).not.toBeNull();
  });
});
