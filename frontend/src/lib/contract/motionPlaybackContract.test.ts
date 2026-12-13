/**
 * The first call of a Live Photo's clip (`openMotionPlayback`) is made through the real request
 * builder and checked against the served route: every query parameter the route requires is in
 * the request. The unit tests inject the api, so they never saw the request `qs()` really builds
 * (an empty list sends no parameter) meet a route that required one.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import { setScopedPrefix } from '$lib/api';
import { openMotionPlayback } from '$components/library/bundles/motionPlayback';

type Param = { name: string; in: string; required?: boolean };
const paths = (
  spec as unknown as { paths: Record<string, { get?: { parameters?: Param[] } }> }
).paths;
const ROUTE = '/curation/projects/{project}/library/photos/{image_id}/motion/playback';

const unplayable = {
  mode: 'none',
  state: 'unavailable',
  media: 'video',
  url: null,
  mime: null,
  ready_s: null,
  duration_s: null,
  retry_after_s: null,
  can_retry: false,
  note: 'No.',
  image_id: 'l1',
  probe_types: [],
};

describe('the first motion playback request', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('carries every query parameter the served route requires', async () => {
    setScopedPrefix('/curation/projects/p');
    const urls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        urls.push(String(url));
        return new Response(JSON.stringify(unplayable), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }),
    );

    await openMotionPlayback('l1');

    const asked = new URL(urls[0]!, 'http://x').searchParams;
    const required = (paths[ROUTE]!.get!.parameters ?? [])
      .filter((p) => p.in === 'query' && p.required)
      .map((p) => p.name);
    for (const name of required) expect(asked.has(name), `query "${name}"`).toBe(true);
  });
});
