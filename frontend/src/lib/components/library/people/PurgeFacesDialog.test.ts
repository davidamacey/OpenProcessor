import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ForgetResponse } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryPeople', () => ({ purgeFaces: vi.fn() }));
import { purgeFaces } from '$lib/api_libraryPeople';
import PurgeFacesDialog from '$lib/components/library/people/PurgeFacesDialog.svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

afterEach(() => {
  vi.mocked(purgeFaces).mockReset();
});

function counts(over: Partial<ForgetResponse> = {}): ForgetResponse {
  return {
    dry_run: true,
    n_faces: 4120,
    n_photos: 1310,
    n_rules: 0,
    n_memories: 0,
    kept_for_models: { n_photos: 0, projects: [], sentence: '' },
    job_id: null,
    ...over,
  };
}

async function open(props: { onclose?: () => void; onpurged?: () => void } = {}) {
  const host = mountUi(PurgeFacesDialog, {
    onclose: props.onclose ?? (() => {}),
    onpurged: props.onpurged ?? (() => {}),
  });
  await vi.waitFor(() => expect(document.body.textContent).toContain('Faces removed'));
  flushSync();
  return host;
}

const confirm = () =>
  [...document.querySelectorAll<HTMLButtonElement>('button')].find(
    (b) => b.textContent?.trim() === 'Remove faces found so far',
  )!;

describe('PurgeFacesDialog', () => {
  it('counts first with a dry run and shows the served counts', async () => {
    vi.mocked(purgeFaces).mockResolvedValue(counts());
    await open();
    expect(purgeFaces).toHaveBeenCalledWith({ dry_run: true, confirm_count: null });
    expect(document.body.textContent).toContain('4,120');
    expect(document.body.textContent).toContain('1,310');
  });

  it('sends the counted faces back to confirm and reports the job', async () => {
    vi.mocked(purgeFaces)
      .mockResolvedValueOnce(counts())
      .mockResolvedValueOnce(counts({ dry_run: false, job_id: 'job-1' }));
    const onpurged = vi.fn();
    const onclose = vi.fn();
    const success = vi.spyOn(toastStore, 'success');
    await open({ onpurged, onclose });
    confirm().click();
    await vi.waitFor(() => expect(onpurged).toHaveBeenCalledTimes(1));
    expect(purgeFaces).toHaveBeenLastCalledWith({ dry_run: false, confirm_count: 4120 });
    expect(success).toHaveBeenCalledWith(expect.stringContaining('4,120 faces'));
    expect(onclose).toHaveBeenCalled();
  });

  it('shows the served sentence about trained models when copies are kept', async () => {
    vi.mocked(purgeFaces).mockResolvedValue(
      counts({
        kept_for_models: {
          n_photos: 5,
          projects: [],
          sentence: 'Five photos stay for models.',
        },
      }),
    );
    await open();
    expect(document.body.textContent).toContain('Five photos stay for models.');
  });

  it('shows the served refusal and keeps the dialog open when the count changed', async () => {
    vi.mocked(purgeFaces)
      .mockResolvedValueOnce(counts())
      .mockRejectedValueOnce(
        Object.assign(new Error('x'), { detail: 'The faces changed. Count again.' }),
      );
    const onpurged = vi.fn();
    await open({ onpurged });
    confirm().click();
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=purge-failure]')).not.toBeNull(),
    );
    expect(onpurged).not.toHaveBeenCalled();
  });

  it('cannot be confirmed while counting or when the count failed', async () => {
    vi.mocked(purgeFaces).mockRejectedValue(new Error('down'));
    mountUi(PurgeFacesDialog, { onclose: () => {}, onpurged: () => {} });
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=purge-error]')).not.toBeNull(),
    );
    expect(confirm().disabled).toBe(true);
  });
});
