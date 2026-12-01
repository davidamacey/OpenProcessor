import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import AuditRows from './AuditRows.svelte';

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
const headers = (el: HTMLElement) =>
  [...el.querySelectorAll('thead th')].map((th) => th.textContent!.trim());

describe('AuditRows', () => {
  it("a person's own activity has no event or person column", () => {
    const el = mountUi(AuditRows, {
      rows: [event()],
      label: 'Activity',
      testIdPrefix: 'activity',
    });
    expect(headers(el)).not.toContain('Event');
    expect(headers(el)).not.toContain('Person');
    expect(el.querySelector('[data-testid="activity-e1"]')!.textContent).toContain(
      'Ben signed in with a password.',
    );
  });

  it("the administrator's log adds the kind and who did it, and who it was about", () => {
    const el = mountUi(AuditRows, {
      rows: [
        event({
          kind_label: 'Deletion scheduled',
          actor_name: 'Sam',
          subject_name: 'Ben',
        }),
      ],
      label: 'Audit log',
      testIdPrefix: 'audit',
      byPerson: true,
    });
    expect(headers(el)).toEqual(
      expect.arrayContaining(['Event', 'Person', 'What happened', 'Result']),
    );
    const row = el.querySelector('[data-testid="audit-e1"]')!.textContent!;
    expect(row).toContain('Deletion scheduled');
    expect(row).toContain('Sam');
    expect(row).toContain('about Ben');
  });

  it('shows the served result words and an unknown result in a neutral chip', () => {
    const el = mountUi(AuditRows, {
      rows: [event({ outcome: 'later', outcome_label: 'Queued' })],
      label: 'Activity',
      testIdPrefix: 'activity',
    });
    expect(el.querySelector('.chip')!.textContent).toContain('Queued');
    expect(el.querySelector('.chip-success')).toBeNull();
  });
});
