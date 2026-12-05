import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { adminUser, usersPage } from './testSupport';

const api = vi.hoisted(() => ({ listAudit: vi.fn(), listAdminUsers: vi.fn() }));
vi.mock('$lib/api_admin', async (orig) => ({
  ...(await orig<typeof import('$lib/api_admin')>()),
  ...api,
}));

import AuditTable from './AuditTable.svelte';

const sentinels = stubSentinels();

const event = (over: Record<string, unknown> = {}) => ({
  event_id: 'e1',
  at: '2026-12-01T09:30:00Z',
  kind: 'sign_in',
  kind_label: 'Signed in',
  outcome: 'ok',
  outcome_label: 'Done',
  actor_user_id: 'u2',
  actor_name: 'Ben',
  subject_user_id: null,
  subject_name: null,
  project_id: null,
  address: '192.168.1.20',
  device: 'Firefox on Linux',
  summary: 'Ben signed in with a password.',
  detail: {},
  ...over,
});
const page = (events: unknown[], next: string | null = null) => ({
  events,
  kind_options: [
    { value: 'sign_in', label: 'Signed in' },
    { value: 'sign_in_failed', label: 'Sign-in failed' },
  ],
  next_cursor: next,
  total: null as number | null,
  total_capped: false,
});
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const set = (id: string, value: string) => {
  const el = q(id) as HTMLInputElement | HTMLSelectElement;
  el.value = value;
  el.dispatchEvent(
    new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }),
  );
  flushSync();
};

describe('AuditTable', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    api.listAdminUsers.mockResolvedValue(usersPage([adminUser()]));
  });

  it('shows the served words of each row and pages by the served cursor', async () => {
    api.listAudit
      .mockResolvedValueOnce(page([event()], 'c2'))
      .mockResolvedValueOnce(
        page([event({ event_id: 'e2', summary: 'Ben signed out.' })]),
      );
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('audit-e1')).not.toBeNull());
    expect(q('audit-e1')!.textContent).toContain('Ben signed in with a password.');
    expect(q('audit-e1')!.textContent).toContain('Done');
    sentinels.enter();
    await vi.waitFor(() => expect(q('audit-e2')).not.toBeNull());
    expect(api.listAudit.mock.calls[1]![1]).toBe('c2');
  });

  it('says how many events are shown of the served total, and "10,000+" when the server capped it', async () => {
    api.listAudit.mockResolvedValueOnce({
      ...page([event()], 'c2'),
      total: 10_000,
      total_capped: true,
    });
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('audit-count')).not.toBeNull());
    expect(q('audit-count')!.textContent!.trim()).toBe('1 of 10,000+ events');
  });

  it('the kind filter offers the served kinds and reads the first page again with the choice', async () => {
    api.listAudit.mockResolvedValue(page([event()]));
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('audit-e1')).not.toBeNull());
    await vi.waitFor(() =>
      expect(q('audit-kind')!.querySelectorAll('option').length).toBe(3),
    );
    set('audit-kind', 'sign_in_failed');
    await vi.waitFor(() =>
      expect(api.listAudit.mock.calls.at(-1)![0]).toMatchObject({
        kind: 'sign_in_failed',
      }),
    );
    expect(api.listAudit.mock.calls.at(-1)![1]).toBeNull();
  });

  it('the person filter lists the people of the server and sends the wire id', async () => {
    api.listAudit.mockResolvedValue(page([event()]));
    mountUi(AuditTable);
    await vi.waitFor(() =>
      expect(q('audit-person')!.querySelectorAll('option').length).toBe(2),
    );
    set('audit-person', 'u2');
    await vi.waitFor(() =>
      expect(api.listAudit.mock.calls.at(-1)![0]).toMatchObject({ user_id: 'u2' }),
    );
  });

  it('a range of days is sent as the start of the first day and the start of the day after the last', async () => {
    api.listAudit.mockResolvedValue(page([event()]));
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('audit-e1')).not.toBeNull());
    set('audit-from', '2026-12-01');
    set('audit-to', '2026-12-02');
    await vi.waitFor(() => {
      const f = api.listAudit.mock.calls.at(-1)![0];
      expect(f.from).toBe(new Date(2026, 11, 1).toISOString());
      expect(f.to).toBe(new Date(2026, 11, 3).toISOString());
    });
  });

  it('an empty filtered list says so and Clear filters brings the rows back', async () => {
    api.listAudit.mockResolvedValueOnce(page([event()])).mockResolvedValueOnce(page([]));
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('audit-e1')).not.toBeNull());
    set('audit-kind', 'sign_in_failed');
    await vi.waitFor(() =>
      expect(q('empty-state')!.textContent).toContain('No events match'),
    );
    api.listAudit.mockResolvedValue(page([event()]));
    q('audit-clear')!.click();
    await vi.waitFor(() => expect(q('audit-e1')).not.toBeNull());
  });

  it('a failed read shows the error', async () => {
    api.listAudit.mockRejectedValue(new Error('could not read the log'));
    mountUi(AuditTable);
    await vi.waitFor(() => expect(q('error-state')).not.toBeNull());
  });
});
