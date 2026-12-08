import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { ConfigEditorView } from '$lib/config/configEditor.svelte';
import ConfigRevisions from './ConfigRevisions.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

function render(revisions: unknown): HTMLDivElement {
  const ed = {
    revisions,
    revisionError: null,
    doc: { revision: 2, active: false, active_revision: null },
    viewing: null,
    viewRevision: async () => {},
  } as unknown as ConfigEditorView;
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ConfigRevisions, { target, props: { ed } });
  flushSync();
  return target;
}

describe('ConfigRevisions', () => {
  it('says so, in the empty-state pattern, when there are no revisions', () => {
    const el = render([]);
    const empty = el.querySelector(
      '[data-testid="revisions-empty"] [data-testid="empty-state"]',
    );
    expect(empty?.textContent).toContain('No revisions yet');
    expect(el.querySelector('[data-testid="revision-row"]')).toBeNull();
  });

  it('lists the served revisions and shows no empty state', () => {
    const el = render([
      {
        revision: 2,
        saved_at: '2026-11-19T10:00:00Z',
        description: null,
        cloned_from: null,
      },
    ]);
    expect(el.querySelectorAll('[data-testid="revision-row"]')).toHaveLength(1);
    expect(el.querySelector('[data-testid="empty-state"]')).toBeNull();
  });

  it('draws nothing before the revisions are read', () => {
    expect(render(null).querySelector('section')).toBeNull();
  });
});
