import { describe, expect, it, vi } from 'vitest';
import type { MotionPlayback, ProbeType } from '$contracts/ts/libraryWire';
import { openMotionPlayback, type MotionApi } from './motionPlayback';

const probe = (key: string, mime: string): ProbeType => ({
  key,
  mime,
  alt_mime: null,
  decoding_type: 'file',
  video: null,
  audio: null,
});

const plan = (over: Partial<MotionPlayback>): MotionPlayback => ({
  mode: 'direct',
  state: 'ready',
  media: 'video',
  url: '/curation/projects/p/library/photos/l1/files/motion',
  mime: 'video/quicktime',
  ready_s: null,
  duration_s: 2.5,
  retry_after_s: null,
  can_retry: false,
  note: '',
  image_id: 'l1',
  probe_types: [probe('original', 'hevc-mov'), probe('remux', 'hevc-mp4')],
  ...over,
});

describe('openMotionPlayback', () => {
  it('asks the browser about the served probes and plays the url the plan gives', async () => {
    const remux = '/curation/projects/p/library/videos/l1/remux';
    const get = vi.fn(async (_id: string, q: { supported: string[] }) =>
      q.supported.includes('remux')
        ? plan({ mode: 'remux', url: remux, mime: 'video/mp4' })
        : plan({ mode: 'none', state: 'unavailable', url: null, note: 'No.' }),
    );
    const post = vi.fn(async () =>
      plan({ mode: 'remux', url: remux, mime: 'video/mp4' }),
    );
    const api: MotionApi = { get, post };
    const env = {
      decodingInfo: undefined,
      canPlayType: (mime: string) => (mime === 'hevc-mp4' ? 'probably' : ''),
      isTypeSupported: () => false,
    };

    const controller = await openMotionPlayback('l1', { api, env });

    expect(get.mock.calls[0]?.[1]).toEqual({ supported: [], failed: [] });
    expect(get.mock.calls.at(-1)?.[1].supported).toEqual(['remux']);
    expect(controller.src).toContain(remux);
    expect(controller.src).not.toContain('/files/motion');
    controller.destroy();
  });

  it('serves the refusal as the served words and plays nothing', async () => {
    const api: MotionApi = {
      get: vi.fn(async () =>
        plan({
          mode: 'none',
          state: 'unavailable',
          url: null,
          note: 'This clip cannot be played here.',
        }),
      ),
      post: vi.fn(),
    };
    const controller = await openMotionPlayback('l1', {
      api,
      env: {
        decodingInfo: undefined,
        canPlayType: () => '',
        isTypeSupported: () => false,
      },
    });
    expect(controller.src).toBeNull();
    expect(controller.note).toBe('This clip cannot be played here.');
    controller.destroy();
  });
});
