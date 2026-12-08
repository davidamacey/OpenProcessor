import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import SendToProjectDialog from './SendToProjectDialog.svelte';
import { testProject, testProjectsResponse } from '$lib/test/fixtures/projects';

const SLUGS = Array.from(
  { length: 52 },
  (_, i) => `proj-${String(i + 1).padStart(2, '0')}`,
);
let instance: ReturnType<typeof mount> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  document.body.innerHTML = '';
  vi.unstubAllGlobals();
});

describe('SendToProjectDialog targets', () => {
  it('offers the 52nd project of two served pages', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        const second = String(url).includes('cursor=c1');
        const rows = (second ? SLUGS.slice(50) : SLUGS.slice(0, 50)).map((slug) =>
          testProject({ slug }),
        );
        return new Response(
          JSON.stringify(
            testProjectsResponse(rows, { total: 52, next_cursor: second ? null : 'c1' }),
          ),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }),
    );
    instance = mount(SendToProjectDialog, {
      target: document.body,
      props: { parts: [], onclose: vi.fn() },
    });
    await vi.waitFor(() => {
      flushSync();
      const values = [
        ...document.querySelectorAll<HTMLOptionElement>(
          '[data-testid="send-project"] option',
        ),
      ].map((o) => o.value);
      expect(values).toHaveLength(52);
      expect(values).toContain('proj-52');
    });
  });
});
