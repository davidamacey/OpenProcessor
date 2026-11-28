import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_librarySettings', () => ({ getLibrarySettings: vi.fn() }));
vi.mock('$lib/api_libraryPeople', () => ({ purgeFaces: vi.fn() }));
import { getLibrarySettings } from '$lib/api_librarySettings';
import FacesOffState from '$lib/components/library/people/FacesOffState.svelte';
import { librarySettings } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  vi.mocked(getLibrarySettings).mockReset();
});

const SENTENCE = 'Face recognition is off for this library.';

async function open(settings: ReturnType<typeof librarySettings> | Error) {
  if (settings instanceof Error)
    vi.mocked(getLibrarySettings).mockRejectedValue(settings);
  else vi.mocked(getLibrarySettings).mockResolvedValue(settings);
  const host = mountUi(FacesOffState, { message: SENTENCE });
  await vi.waitFor(() =>
    expect(
      host.querySelector('[data-testid=faces-off-acts], [data-testid=faces-off-unread]'),
    ).not.toBeNull(),
  );
  return host;
}

describe('FacesOffState', () => {
  it('says the served sentence under a plain title', async () => {
    const host = await open(librarySettings({ faces_enabled: false }));
    expect(host.textContent).toContain('Face recognition is off');
    expect(host.textContent).toContain(SENTENCE);
  });

  it('offers the settings and the purge when only the library switch is off', async () => {
    const host = await open(librarySettings({ faces_enabled: false }));
    expect(host.querySelector('[data-testid=faces-off-settings]')).not.toBeNull();
    expect(host.querySelector('[data-testid=faces-off-purge]')).not.toBeNull();
  });

  it('offers no switch to turn on when the server has face recognition off', async () => {
    const host = await open(
      librarySettings({ faces_enabled: true, faces_available: false }),
    );
    expect(host.querySelector('[data-testid=faces-off-settings]')).toBeNull();
    expect(host.querySelector('[data-testid=faces-off-purge]')).not.toBeNull();
  });

  it('offers no purge when the settings are not readable (fail closed)', async () => {
    const host = await open(new Error('down'));
    expect(host.querySelector('[data-testid=faces-off-purge]')).toBeNull();
    expect(host.textContent).toContain(SENTENCE);
  });
});
