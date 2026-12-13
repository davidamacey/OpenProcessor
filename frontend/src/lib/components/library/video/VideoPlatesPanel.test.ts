/** The plates panel: the served plates by track, a press seeks to the second the vehicle came into view, and nothing is drawn while plates are off or none were read. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoPlate, VideoPlates } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import VideoPlatesPanel from './VideoPlatesPanel.svelte';

const api = vi.hoisted(() => ({ getVideoPlates: vi.fn() }));
vi.mock('$lib/api_libraryVideo', () => api);

const plate = (over: Partial<VideoPlate> = {}): VideoPlate => ({
  track_no: 3,
  class_name: 'car',
  start_s: 3.5,
  end_s: 11,
  reading: {
    text: 'AB-123-CD',
    tier: 'confident',
    agreement: 'agree',
    texts: null,
    reader: null,
  },
  still_url: '/curation/projects/holiday/library/videos/v1/still?t_ms=4000',
  box: [0.42, 0.55, 0.61, 0.63],
  redact: [],
  redact_pending: false,
  ...over,
});
const plates = (...tracks: VideoPlate[]): VideoPlates => ({ tracks });
const rows = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLElement>('[data-testid="video-plate"]'),
];

beforeEach(() => api.getVideoPlates.mockReset());

describe('VideoPlatesPanel', () => {
  it('lists each plate with its text, its time in the video and the kept still with the plate box', async () => {
    api.getVideoPlates.mockResolvedValue(
      plates(
        plate(),
        plate({
          track_no: 4,
          still_url: null,
          reading: {
            text: 'XY-9',
            tier: 'partial',
            agreement: 'single',
            texts: null,
            reader: null,
          },
        }),
      ),
    );
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek: vi.fn() });
    expect(el.querySelector('[data-testid="video-plates-loading"]')).not.toBeNull();
    await vi.waitFor(() => expect(rows(el).length).toBe(2));
    const first = rows(el)[0]!;
    expect(first.textContent).toContain('AB-123-CD');
    expect(first.textContent).toContain('0:03');
    expect(first.querySelector('img')!.getAttribute('src')).toContain(
      '/videos/v1/still?t_ms=4000',
    );
    const box = first.querySelector<HTMLElement>('[data-testid="video-plate-box"]')!;
    expect(box.style.left).toBe('42%');
    expect(box.style.top).toBe('55%');
    expect(rows(el)[1]!.querySelector('img')).toBeNull();
  });

  it('draws the served cover over the kept still, and covers the whole still while the boxes are not all there', async () => {
    api.getVideoPlates.mockResolvedValue(
      plates(
        plate({
          redact: [{ kind: 'plate', style: 'cover', box: [0.4, 0.5, 0.65, 0.66] }],
        }),
        plate({ track_no: 4, redact_pending: true }),
        plate({ track_no: 5, still_url: null }),
      ),
    );
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek: vi.fn() });
    await vi.waitFor(() => expect(rows(el).length).toBe(3));
    const [covered, pending, plain] = rows(el);
    const drawn = covered!.querySelector<HTMLElement>('[data-testid="redact-box"]')!;
    expect([drawn.dataset.kind, drawn.dataset.style, drawn.style.left]).toEqual([
      'plate',
      'cover',
      '40%',
    ]);
    expect(pending!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
    expect(plain!.querySelector('[data-testid="redact-box"]')).toBeNull();
  });

  it('moves the player to the second the vehicle came into view', async () => {
    api.getVideoPlates.mockResolvedValue(
      plates(plate(), plate({ track_no: 4, start_s: 70 })),
    );
    const onseek = vi.fn();
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek });
    await vi.waitFor(() => expect(rows(el).length).toBe(2));
    rows(el)[1]!.querySelector<HTMLButtonElement>('button')!.click();
    expect(onseek).toHaveBeenCalledWith(70);
  });

  it('draws nothing while plates are off', async () => {
    const off = {
      detail: { error: 'plate_text_off', message: 'Plate text is not stored' },
    };
    api.getVideoPlates.mockRejectedValueOnce(new ApiError(400, 'x', off));
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek: vi.fn() });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="video-plates-loading"]')).toBeNull(),
    );
    expect(el.textContent).not.toContain('did not load');
    expect(api.getVideoPlates).toHaveBeenCalledTimes(1);
    expect(el.querySelector('[data-testid="video-plates"]')).toBeNull();
  });

  it('draws nothing when no plate was read in the video', async () => {
    api.getVideoPlates.mockResolvedValue(plates());
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek: vi.fn() });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="video-plates-loading"]')).toBeNull(),
    );
    expect(el.querySelector('[data-testid="video-plates"]')).toBeNull();
  });

  it('shows another failure with a retry that reads again', async () => {
    api.getVideoPlates.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VideoPlatesPanel, { imageId: 'v1', onseek: vi.fn() });
    await vi.waitFor(() => expect(el.textContent).toContain('The plates did not load'));
    api.getVideoPlates.mockResolvedValue(plates(plate()));
    [...el.querySelectorAll('button')]
      .find((b) => /try again|retry/i.test(b.textContent ?? ''))!
      .click();
    await vi.waitFor(() => expect(rows(el).length).toBe(1));
  });
});
