import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { PersonLink, Person } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_sharing', () => ({
  getPersonLinks: vi.fn(),
  acceptPersonLink: vi.fn(),
  refusePersonLink: vi.fn(),
  removePersonLink: vi.fn(),
  findPersonLinks: vi.fn(),
  putShareOptout: vi.fn(),
}));
vi.mock('$lib/api_jobs', () => ({ getJob: vi.fn() }));
import { getJob } from '$lib/api_jobs';
import { deferredJob, jobView, startedRef } from '$lib/test/jobFixture';
import * as api from '$lib/api_sharing';
import PersonLinksPanel from '$lib/components/sharing/owner/PersonLinksPanel.svelte';
import { personShareItems } from '$lib/components/sharing/owner/personShareMenu';
import { person } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  for (const f of Object.values(api)) (f as ReturnType<typeof vi.fn>).mockReset();
  document.body.textContent = '';
});

const link = (over: Partial<PersonLink> = {}): PersonLink => ({
  link_id: 'pl1',
  state: 'proposed',
  person_id: 'p1',
  person_name: 'Mum',
  owner_name: 'Sam',
  crop_url: '/curation/shared/albums/s/photos/i/thumbnail',
  active: false,
  created_at: '2026-12-01T09:30:00Z',
  decided_at: null,
  ...over,
});
const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`);

async function open(links: PersonLink[]) {
  vi.mocked(api.getPersonLinks).mockResolvedValue({ links, sentence: null });
  const host = mountUi(PersonLinksPanel, { personId: 'p1' });
  host.querySelector<HTMLElement>('summary')!.click();
  await vi.waitFor(() =>
    expect(q('person-link') ?? q('person-links-none')).not.toBeNull(),
  );
  return host;
}

describe('PersonLinksPanel', () => {
  it('shows a proposal with the share picture and no name of the other library', async () => {
    await open([link()]);
    const img = q('person-link')!.querySelector('img')!;
    expect(img.getAttribute('src')).toContain(
      '/curation/shared/albums/s/photos/i/thumbnail',
    );
    expect(q('person-link')!.textContent).toContain('A person in Sam');
    expect(document.body.textContent).toContain('1 to check');
  });

  it('accepts a proposal and then offers to remove the link', async () => {
    vi.mocked(api.acceptPersonLink).mockResolvedValue({
      links: [link({ state: 'accepted', active: true })],
      sentence: null,
    });
    await open([link()]);
    q('person-link-accept')!.click();
    await vi.waitFor(() =>
      expect(api.acceptPersonLink).toHaveBeenCalledWith('p1', 'pl1'),
    );
    await vi.waitFor(() =>
      expect(q('person-link-undo')?.textContent).toContain('Remove the link'),
    );
    expect(q('person-link')!.textContent).toContain('Names are shared');
  });

  it('refuses a proposal', async () => {
    vi.mocked(api.refusePersonLink).mockResolvedValue({
      links: [link({ state: 'refused' })],
      sentence: null,
    });
    await open([link()]);
    q('person-link-refuse')!.click();
    await vi.waitFor(() =>
      expect(api.refusePersonLink).toHaveBeenCalledWith('p1', 'pl1'),
    );
    await vi.waitFor(() => expect(q('person-link-undo')?.textContent).toContain('Undo'));
  });

  it('says there is nothing to propose and can look again', async () => {
    const job = deferredJob();
    vi.mocked(getJob).mockReturnValue(job.read);
    vi.mocked(api.findPersonLinks).mockResolvedValue(startedRef('Look for the person'));
    await open([]);
    expect(q('person-links-none')).not.toBeNull();
    q('person-links-find')!.click();
    await vi.waitFor(() => expect(getJob).toHaveBeenCalled());
    flushSync();
    expect(q('followed-job')).not.toBeNull();
    expect(api.getPersonLinks).toHaveBeenCalledTimes(1);
    vi.mocked(api.getPersonLinks).mockResolvedValue({ links: [link()], sentence: null });
    job.end('completed');
    await vi.waitFor(() => expect(q('person-link')).not.toBeNull());
  });

  it('says why a failed look failed', async () => {
    vi.mocked(getJob).mockResolvedValue(
      jobView('failed', { error_message: 'The shared library is closed.' }),
    );
    vi.mocked(api.findPersonLinks).mockResolvedValue(startedRef('Look for the person'));
    await open([]);
    q('person-links-find')!.click();
    await vi.waitFor(() =>
      expect(q('followed-job')?.textContent).toContain('The shared library is closed.'),
    );
  });
});

describe('the person menu act', () => {
  it('keeps the person out of every share', async () => {
    vi.mocked(api.putShareOptout).mockResolvedValue({ links: [], sentence: null });
    const [item] = personShareItems(person({ person_id: 'p9', name: 'Ana' }) as Person);
    expect(item!.label).toBe('Never share this person');
    item!.onselect!();
    await vi.waitFor(() =>
      expect(api.putShareOptout).toHaveBeenCalledWith('p9', { never_share: true }),
    );
  });
});
