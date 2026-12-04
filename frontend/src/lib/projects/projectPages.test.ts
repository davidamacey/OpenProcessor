import { afterEach, describe, expect, it, vi } from 'vitest';
import { listProjectPages } from '$lib/projects/projectPages';
import { testProject, testProjectsResponse } from '$lib/test/fixtures/projects';

const SLUGS = Array.from(
  { length: 52 },
  (_, i) => `proj-${String(i + 1).padStart(2, '0')}`,
);

afterEach(() => vi.unstubAllGlobals());

describe('listProjectPages', () => {
  it('reads both pages of 52 served projects, so the 52nd is found', async () => {
    const urls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        urls.push(String(url));
        const second = String(url).includes('cursor=c1');
        const rows = (second ? SLUGS.slice(50) : SLUGS.slice(0, 50)).map((slug) =>
          testProject({ slug }),
        );
        return new Response(
          JSON.stringify(
            testProjectsResponse(rows, {
              total: 52,
              next_cursor: second ? null : 'c1',
              max_limit: 200,
            }),
          ),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }),
    );
    const all = await listProjectPages({ selectable: true });
    expect(all).toHaveLength(52);
    expect(all.some((p) => p.slug === 'proj-52')).toBe(true);
    expect(urls).toHaveLength(2);
    expect(urls[1]).toMatch(/limit=200/);
  });
});
