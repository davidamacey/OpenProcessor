import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Memory } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import TitleSuggestion from './TitleSuggestion.svelte';

const api = { useTitleDraft: vi.fn(), dismissTitleDraft: vi.fn(), patchMemory: vi.fn() };
vi.mock('$lib/api_libraryMemories', () => ({
  useTitleDraft: (...a: unknown[]) => api.useTitleDraft(...a),
  dismissTitleDraft: (...a: unknown[]) => api.dismissTitleDraft(...a),
  patchMemory: (...a: unknown[]) => api.patchMemory(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const memory = (state: string | null, title = 'Lisbon'): Memory =>
  ({
    memory_id: 'm1',
    title,
    revision: 3,
    title_draft:
      state === null ? null : { text: 'Summer in Lisbon', device: 'Anna iPhone', state },
  }) as unknown as Memory;
const by = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

beforeEach(() => {
  for (const f of Object.values(api)) f.mockReset();
  toastStore.toasts = [];
});

describe('the title suggestion', () => {
  it('shows an offered draft with its device and Use and Dismiss', () => {
    const el = mountUi(TitleSuggestion, { memory: memory('offered'), onmemory: vi.fn() });
    const card = by(el, 'title-suggestion')!;
    expect(card.textContent).toContain('Summer in Lisbon');
    expect(card.textContent).toContain('Anna iPhone');
    expect(by(el, 'title-suggestion-use')).not.toBeNull();
    expect(by(el, 'title-suggestion-dismiss')).not.toBeNull();
  });

  it.each([null, 'used', 'dismissed'])(
    'draws nothing for a draft that is %s',
    (state) => {
      const el = mountUi(TitleSuggestion, { memory: memory(state), onmemory: vi.fn() });
      expect(by(el, 'title-suggestion')).toBeNull();
    },
  );

  it('Use hands up the memory with the new title and offers Undo', async () => {
    const done = { ...memory('used', 'Summer in Lisbon'), revision: 4 };
    api.useTitleDraft.mockResolvedValue(done);
    api.patchMemory.mockResolvedValue(memory(null));
    const onmemory = vi.fn();
    const el = mountUi(TitleSuggestion, { memory: memory('offered'), onmemory });
    by(el, 'title-suggestion-use')!.click();
    await settle();
    expect(api.useTitleDraft).toHaveBeenCalledWith('m1');
    expect(onmemory).toHaveBeenCalledWith(done);
    const toast = toastStore.toasts[0];
    expect(toast.action?.label).toBe('Undo');
    toast.action!.run();
    await settle();
    expect(api.patchMemory).toHaveBeenCalledWith('m1', {
      title: 'Lisbon',
      subtitle: null,
      state: null,
      note: null,
      expected_revision: 4,
    });
  });

  it('shows the served sentence when the memory changed since the phone read it', async () => {
    const body = {
      detail: { error: 'title_facts_changed', message: 'The memory changed. Ask again.' },
    };
    api.useTitleDraft.mockRejectedValue(new ApiError(409, '/x', body));
    const onmemory = vi.fn();
    const el = mountUi(TitleSuggestion, { memory: memory('offered'), onmemory });
    by(el, 'title-suggestion-use')!.click();
    await settle();
    expect(
      el.querySelector('[data-testid=title-suggestion-error]')?.textContent,
    ).toContain('The memory changed. Ask again.');
    expect(onmemory).not.toHaveBeenCalled();
  });

  it('Dismiss hands up the memory the server answers', async () => {
    const done = memory('dismissed');
    api.dismissTitleDraft.mockResolvedValue(done);
    const onmemory = vi.fn();
    const el = mountUi(TitleSuggestion, { memory: memory('offered'), onmemory });
    by(el, 'title-suggestion-dismiss')!.click();
    await settle();
    expect(api.dismissTitleDraft).toHaveBeenCalledWith('m1');
    expect(onmemory).toHaveBeenCalledWith(done);
  });
});
